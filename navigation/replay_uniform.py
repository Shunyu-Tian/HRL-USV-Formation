"""Unique uniform samples; outcomes are diagnostics, never replay priorities."""
from array import array
from collections import Counter
import numpy as np
import torch

NAMES = ('success', 'collision', 'timeout', 'encounter', 'her', 'ordinary')
OUTCOMES = ('unfinished', 'success', 'collision', 'timeout')
FIELDS = ('states', 'next_states', 'actions', 'rewards', 'discounts', 'source',
          'bucket', 'episode', 'stage', 'episode_outcome')

class Replay:
    def __init__(self, capacity, state_dim, seed, her_max_fraction=.25, current_stage_fraction=.8):
        if capacity < 1 or not 0 < current_stage_fraction <= 1 or not 0 <= her_max_fraction < 1:
            raise ValueError('Invalid replay configuration')
        self.capacity=capacity; self.state_dim=state_dim; self.rng=np.random.default_rng(seed)
        self.size=0; self.position=0; self.active_stage=None
        self.her_max_fraction=her_max_fraction; self.current_stage_fraction=current_stage_fraction; self.her_size=0
        self.states=np.empty((capacity,state_dim),np.float32); self.next_states=np.empty_like(self.states)
        self.actions=np.empty((capacity,2),np.float32); self.rewards=np.empty((capacity,1),np.float32)
        self.discounts=np.empty((capacity,1),np.float32)
        self.source=np.empty(capacity,np.int8); self.bucket=np.empty(capacity,np.int8)
        self.episode=np.empty(capacity,np.int32); self.stage=np.empty(capacity,np.int8)
        self.episode_outcome=np.empty(capacity,np.int8)
        # Packed indices avoid per-transition Python dictionaries at 1.2M capacity.
        self.stage_positions=np.empty(capacity,np.int32); self.stage_indices={}
        self.bucket_sizes=np.zeros(len(NAMES),np.int64)
        self.sample_counts={}; self.insert_counts=Counter(); self.last_indices=np.empty(0,np.int64)
    def set_stage(self,stage):
        if not 0<=stage<=4: raise ValueError('Unknown curriculum stage')
        if any(s>stage and len(indices) for s,indices in self.stage_indices.items()):
            raise ValueError('Future-stage experience cannot enter an earlier curriculum')
        self.active_stage=int(stage)
    def stage_size(self,stage):
        return len(self.stage_indices.get(stage,()))
    def can_add_her(self,count):
        if count>self.capacity:return False
        overwritten=0
        for offset in range(count):
            i=(self.position+offset)%self.capacity
            if self.size==self.capacity or i<self.size:overwritten+=int(self.source[i])
            if self.her_size+offset+1-overwritten>self.her_max_fraction*min(self.size+offset+1,self.capacity)+1e-9:return False
        return True
    def add(self,state,action,reward,next_state,discount,*,outcome='ordinary',source='real',encounter=False,episode=0,stage=0):
        if outcome not in ('ordinary','success','collision','timeout'):raise ValueError('Explicit terminal outcome required')
        if source not in ('real','her') or not 0<=stage<=4:raise ValueError('Unknown provenance/stage')
        if self.active_stage is not None and stage>self.active_stage:raise ValueError('Future-stage insertion')
        if outcome!='ordinary' and discount!=0:raise ValueError('Task terminal must not bootstrap')
        if outcome=='ordinary' and not 0<discount<=1:raise ValueError('Nonterminal discount must be in (0,1]')
        if np.shape(state)!=(self.state_dim,) or np.shape(next_state)!=(self.state_dim,) or np.shape(action)!=(2,):raise ValueError('Replay shape mismatch')
        if not all(np.isfinite(x).all() for x in (state,action,reward,next_state,discount)):raise FloatingPointError('Invalid replay data')
        if source=='her' and not self.can_add_her(1):return False
        i=self.position
        if self.size==self.capacity:
            members=self.stage_indices[int(self.stage[i])]; at=int(self.stage_positions[i]); last=members.pop()
            if at<len(members):members[at]=last; self.stage_positions[last]=at
            self.bucket_sizes[self.bucket[i]]-=1; self.her_size-=int(self.source[i])
        name=outcome if outcome!='ordinary' else 'her' if source=='her' else 'encounter' if encounter else 'ordinary'
        self.states[i]=state; self.actions[i]=action; self.rewards[i]=reward; self.next_states[i]=next_state; self.discounts[i]=discount
        self.source[i]=source=='her'; self.bucket[i]=NAMES.index(name); self.episode[i]=episode; self.stage[i]=stage
        self.episode_outcome[i]=0
        members=self.stage_indices.setdefault(stage,array('I')); self.stage_positions[i]=len(members); members.append(i)
        self.bucket_sizes[self.bucket[i]]+=1
        self.position=(i+1)%self.capacity; self.size=min(self.size+1,self.capacity)
        self.insert_counts[f'{source}/{name}']+=1; self.her_size+=int(source=='her')
        return True
    def finish_episode(self,episode,stage,outcome):
        if outcome not in OUTCOMES[1:]:raise ValueError('Completed real episode outcome required')
        mask=(self.episode[:self.size]==episode)&(self.stage[:self.size]==stage)
        # HER retains its own terminal outcome; this label is its source episode.
        self.episode_outcome[:self.size][mask]=OUTCOMES.index(outcome)
    def _choose(self,stages,count):
        if not count:return []
        groups=[self.stage_indices[s] for s in sorted(stages) if self.stage_size(s)]
        offsets=np.cumsum([0]+[len(g) for g in groups])
        positions=self.rng.choice(int(offsets[-1]),count,replace=False)
        group_ids=np.searchsorted(offsets[1:],positions,side='right')
        return [groups[int(g)][int(p-offsets[g])] for p,g in zip(positions,group_ids)]
    def sample(self,batch_size):
        if not 0<batch_size<=self.size:raise ValueError('Need at least batch_size distinct transitions')
        if self.active_stage is None:chosen=self._choose(self.stage_indices,batch_size)
        else:
            current_size=self.stage_size(self.active_stage); prior_size=self.size-current_size
            if current_size<batch_size:raise ValueError('Collect a full fresh-stage batch before learning')
            prior_count=min(prior_size,round(batch_size*(1-self.current_stage_fraction)))
            chosen=self._choose([self.active_stage],batch_size-prior_count)
            chosen+=self._choose([s for s in self.stage_indices if s<self.active_stage],prior_count)
        indices=np.asarray(chosen,np.int64)[self.rng.permutation(batch_size)]; self.last_indices=indices
        # Objective: current/prior-stage mixture, not uniform over the whole pool.
        # No PER/outcome bias inside either group, therefore no importance weights.
        weights=np.ones((batch_size,1),np.float32)
        counts=np.bincount(self.bucket[indices],minlength=len(NAMES))
        self.sample_counts={**dict(zip(NAMES,map(int,counts))),
          'strategy':'uniform_without_replacement','active_stage':self.active_stage,
          'stages':{str(s):int((self.stage[indices]==s).sum()) for s in sorted(self.stage_indices)},
          'stage_pool':{str(s):len(v) for s,v in self.stage_indices.items()},
          'source_episode_outcomes':{name:int((self.episode_outcome[indices]==i).sum()) for i,name in enumerate(OUTCOMES)},
          'real':int((self.source[indices]==0).sum()),'her_source':int(self.source[indices].sum()),
          'unique':batch_size,'duplicate_count':0,
          'unique_source_episodes':len(set(zip(self.stage[indices].tolist(),self.episode[indices].tolist()))),
          'weight_min':1.,'weight_max':1.,'effective_sample_size':float(batch_size),
          'pool':dict(zip(NAMES,map(int,self.bucket_sizes)))}
        return (*[torch.from_numpy(a[indices].copy()) for a in (self.states,self.actions,self.rewards,self.next_states,self.discounts)],torch.from_numpy(weights))
    def state_dict(self,copy=True):
        # Synchronous checkpointing may use views, avoiding a second ~1.3 GiB copy.
        return {'schema_version':2,'capacity':self.capacity,'state_dim':self.state_dim,'size':self.size,'position':self.position,
          'rng':self.rng.bit_generator.state,'insert_counts':dict(self.insert_counts),
          'her_max_fraction':self.her_max_fraction,'current_stage_fraction':self.current_stage_fraction,'active_stage':self.active_stage,
          'stage_order':{s:torch.from_numpy(np.frombuffer(v,dtype=np.uint32).copy().astype(np.int64)) for s,v in self.stage_indices.items()},
          **{name:torch.from_numpy(getattr(self,name)[:self.size].copy() if copy else getattr(self,name)[:self.size]) for name in FIELDS}}
    def load_state_dict(self,data):
        if data.get('schema_version')!=2 or any(data[k]!=getattr(self,k) for k in ('state_dim','capacity','her_max_fraction','current_stage_fraction')):
            raise ValueError('Replay schema/configuration changed')
        self.size=int(data['size']); self.position=int(data['position']); self.rng.bit_generator.state=data['rng']
        self.insert_counts=Counter(data['insert_counts']); self.stage_indices={}; self.active_stage=None
        for name in FIELDS:getattr(self,name)[:self.size]=data[name].numpy()
        seen=np.zeros(self.size,bool)
        for stage,order in data['stage_order'].items():
            members=array('I')
            for index in order.numpy():
                i=int(index)
                if not 0<=i<self.size or seen[i] or int(self.stage[i])!=stage:raise ValueError('Corrupt replay index')
                seen[i]=True; self.stage_positions[i]=len(members); members.append(i)
            self.stage_indices[stage]=members
        if not seen.all():raise ValueError('Incomplete replay index')
        if data['active_stage'] is not None:self.set_stage(data['active_stage'])
        self.her_size=int(self.source[:self.size].sum())
        self.bucket_sizes=np.bincount(self.bucket[:self.size],minlength=len(NAMES))

