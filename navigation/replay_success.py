"""Bounded real-success rehearsal, with unique transition identities across pools.

The optimization distribution is an explicit stage/success mixture, not PER.
No failed trajectory or HER relabel can enter the protected success archive.
"""
from collections import Counter, OrderedDict
from copy import deepcopy
import numpy as np
import torch
from replay_uniform import Replay, FIELDS, NAMES, OUTCOMES


class SuccessReplay(Replay):
    def __init__(self, *args, success_fraction=.2, success_capacity=60000,
                 success_episodes_per_stage=12, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= success_fraction <= .3 or success_capacity < 1 or success_episodes_per_stage < 1:
            raise ValueError('Invalid bounded success rehearsal configuration')
        self.success_fraction = success_fraction
        self.success_capacity = success_capacity
        self.success_episodes_per_stage = success_episodes_per_stage
        self.transition_ids = np.empty(self.capacity, np.int64)
        self.next_transition_id = 0
        self.success_archive = OrderedDict()
        self.last_transition_ids = np.empty(0, np.int64)

    def add(self, *args, **kwargs):
        at = self.position
        accepted = super().add(*args, **kwargs)
        if accepted:
            self.transition_ids[at] = self.next_transition_id
            self.next_transition_id += 1
        return accepted

    def finish_episode(self, episode, stage, outcome, *, metadata=None):
        super().finish_episode(episode, stage, outcome)
        if outcome != 'success' or self.success_fraction == 0:
            return
        indices = np.flatnonzero((self.episode[:self.size] == episode) &
            (self.stage[:self.size] == stage) & (self.source[:self.size] == 0))
        if not len(indices) or len(indices) > self.success_capacity:
            return
        indices = indices[np.argsort(self.transition_ids[indices])]
        # Only complete real episodes; no partial FIFO tail masquerades as a trajectory.
        if metadata and metadata.get('decisions', len(indices)) != len(indices):
            return
        if self.bucket[indices[-1]] != NAMES.index('success'):
            return
        meta = metadata or {}
        key = f'{stage}:{episode}'
        if key in self.success_archive:
            return
        stratum=[float(meta.get('wave', 0)), bool(meta.get('detected_boats'))]
        if 'route_family' in meta:stratum.append(int(meta['route_family']))
        self.success_archive[key] = {
            'stage': stage, 'episode': episode,
            'stratum': stratum,
            'data': {k: getattr(self, k)[indices].copy() for k in FIELDS},
            'ids': self.transition_ids[indices].copy()}
        while True:
            items = list(self.success_archive.items())
            same = [(k, v) for k, v in items if v['stage'] == stage]
            total = sum(len(v['ids']) for _, v in items)
            if len(same) <= self.success_episodes_per_stage and total <= self.success_capacity:
                break
            candidates = same if len(same) > self.success_episodes_per_stage else items
            counts = Counter((v['stage'], tuple(v['stratum'])) for _, v in candidates)
            # Evict oldest in the most represented wave/encounter stratum.
            largest = max(counts.values())
            victim = next(k for k, v in candidates if counts[(v['stage'], tuple(v['stratum']))] == largest)
            del self.success_archive[victim]

    def _archive_choices(self, stages, count, excluded):
        if count <= 0:
            return []
        groups = []
        for entry in self.success_archive.values():
            if entry['stage'] not in stages:
                continue
            valid = np.flatnonzero(~np.isin(entry['ids'], list(excluded)))
            if len(valid):
                groups.append((entry, list(self.rng.permutation(valid))))
        self.rng.shuffle(groups)
        selected = []
        while groups and len(selected) < count:
            remaining = []
            for entry, positions in groups:
                if len(selected) == count:
                    break
                index = positions.pop()
                selected.append((entry, index))
                excluded.add(int(entry['ids'][index]))
                if positions:
                    remaining.append((entry, positions))
            groups = remaining
        return selected

    def sample(self, batch_size):
        batch = list(super().sample(batch_size))
        main = self.last_indices.copy()
        ids = self.transition_ids[main].copy()
        labels = {k: getattr(self, k)[main].copy() for k in
                  ('source', 'bucket', 'episode', 'stage', 'episode_outcome')}
        excluded = set(map(int, ids))
        replaced = 0
        maximum_rehearsal = round(batch_size * self.success_fraction)
        archived_stages = {e['stage'] for e in self.success_archive.values()}
        # If FIFO has erased prior-stage data, protected real successes can
        # supply its rehearsal allocation, still under the global 20% limit.
        prior_stages = {s for s in set(self.stage_indices) | archived_stages
                        if self.active_stage is not None and s < self.active_stage}
        if self.active_stage is not None and prior_stages:
            wanted = round(batch_size * (1-self.current_stage_fraction))
            missing = max(0, wanted-int(np.isin(labels['stage'], list(prior_stages)).sum()))
            positions = self.rng.permutation(np.flatnonzero(labels['stage'] == self.active_stage))[:min(missing, maximum_rehearsal)]
            for at, (entry, j) in zip(positions, self._archive_choices(prior_stages, len(positions), excluded)):
                for tensor, name in zip(batch[:5], ('states', 'actions', 'rewards', 'next_states', 'discounts')):
                    tensor[at] = torch.as_tensor(entry['data'][name][j])
                for name in labels: labels[name][at] = entry['data'][name][j]
                ids[at] = entry['ids'][j]; self.last_indices[at] = -1-ids[at]; replaced += 1
        group_sets = ([set(self.stage_indices)] if self.active_stage is None else
                      [{self.active_stage}, prior_stages])
        for stages in group_sets:
            group_mask = np.isin(labels['stage'], list(stages))
            good = (labels['source'] == 0) & (labels['episode_outcome'] == OUTCOMES.index('success'))
            target = round(int(group_mask.sum()) * self.success_fraction)
            needed = min(maximum_rehearsal-replaced, max(0, target-int((group_mask & good).sum())))
            positions = self.rng.permutation(np.flatnonzero(group_mask & ~good))[:needed]
            choices = self._archive_choices(stages, len(positions), excluded)
            for at, (entry, j) in zip(positions, choices):
                for tensor, name in zip(batch[:5], ('states', 'actions', 'rewards', 'next_states', 'discounts')):
                    tensor[at] = torch.as_tensor(entry['data'][name][j])
                for name in labels:
                    labels[name][at] = entry['data'][name][j]
                ids[at] = entry['ids'][j]
                # Negative IDs distinguish protected samples from main-ring offsets.
                self.last_indices[at] = -1 - ids[at]
                replaced += 1
        if len(set(map(int, ids))) != batch_size:
            raise RuntimeError('A physical transition was sampled twice across replay pools')
        self.last_transition_ids = ids
        self.last_labels = {k:v.copy() for k,v in labels.items()}
        self.sample_counts.update(
            dict(zip(NAMES, map(int, np.bincount(labels['bucket'], minlength=len(NAMES))))),
            strategy='success_stage_mixture_without_replacement',
            stages={str(s): int((labels['stage'] == s).sum()) for s in sorted(set(labels['stage']))},
            source_episode_outcomes={n: int((labels['episode_outcome'] == i).sum()) for i, n in enumerate(OUTCOMES)},
            real=int((labels['source'] == 0).sum()), her_source=int(labels['source'].sum()),
            real_success=int(((labels['source'] == 0) & (labels['episode_outcome'] == 1)).sum()),
            success_rehearsal_count=replaced, success_fraction_target=self.success_fraction,
            protected_success_episodes=len(self.success_archive),
            protected_success_transitions=sum(len(v['ids']) for v in self.success_archive.values()),
            unique_source_episodes=len(set(zip(labels['stage'].tolist(), labels['episode'].tolist()))),
            unique=batch_size, duplicate_count=0)
        return tuple(batch)

    def state_dict(self, copy=True):
        result = super().state_dict(copy)
        result['success_replay_version'] = 1
        result['success_config'] = [self.success_fraction, self.success_capacity, self.success_episodes_per_stage]
        result['transition_ids'] = torch.from_numpy(self.transition_ids[:self.size].copy() if copy else self.transition_ids[:self.size])
        result['next_transition_id'] = self.next_transition_id
        result['success_archive'] = [
            {**{k: deepcopy(v) for k, v in entry.items() if k not in ('data', 'ids')},
             'key': key, 'ids': torch.from_numpy(entry['ids'].copy() if copy else entry['ids']),
             'data': {k: torch.from_numpy(v.copy() if copy else v) for k, v in entry['data'].items()}}
            for key, entry in self.success_archive.items()]
        return result

    def load_state_dict(self, data):
        if data.get('success_replay_version') != 1 or data.get('success_config') != [self.success_fraction, self.success_capacity, self.success_episodes_per_stage]:
            raise ValueError('Success replay identity/configuration differs')
        super().load_state_dict(data)
        self.transition_ids[:self.size] = data['transition_ids'].numpy()
        self.next_transition_id = data['next_transition_id']
        self.success_archive = OrderedDict()
        for entry in data['success_archive']:
            self.success_archive[entry['key']] = {
                **{k: deepcopy(v) for k, v in entry.items() if k not in ('key', 'ids', 'data')},
                'ids': entry['ids'].numpy().copy(), 'data': {k: v.numpy().copy() for k, v in entry['data'].items()}}
