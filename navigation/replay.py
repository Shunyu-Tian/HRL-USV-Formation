"""Adapter around the verified EP300 uniform and successful-episode replay."""
from copy import deepcopy
from pathlib import Path
from observation import SIZE,SCHEMA
from replay_success import SuccessReplay
import numpy as np
import torch

class Replay:
    def __init__(self,directory,capacity=1200000,seed=23,create=True,success_fraction=.2,
                 success_capacity=60000,her_max_fraction=.25,success_episodes=12,learning=None):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.core=SuccessReplay(capacity,SIZE,seed,her_max_fraction=her_max_fraction,
            success_fraction=success_fraction,success_capacity=success_capacity,
            success_episodes_per_stage=success_episodes)
        # All seven distance levels and the official start are the SAME static
        # task stage in EP300. They must not be treated as dynamic task stages.
        self.core.set_stage(1);self.episode=0;self.last_sample={}
        self.learning=deepcopy(learning or {})
        self.routes=np.zeros(capacity,np.int16)
        self.current_route=0;self._learning_pools=None
    @property
    def size(self):return self.core.size
    @property
    def success_capacity(self):return self.core.success_capacity
    def begin_episode(self,episode,route=0):
        if episode<=self.episode:raise ValueError('Real episode identity must increase')
        self.episode=int(episode)
        self.current_route=int(route)
    def add(self,s,a,r,n,discount,scene,source=0,route=None,outcome=None):
        if scene!=0:raise ValueError('Validation-map experience cannot enter replay')
        if source not in (0,1):raise ValueError('Invalid source')
        if outcome is None:
            if discount==0:raise ValueError('Terminal replay requires an explicit outcome')
            outcome='ordinary'
        at=self.core.position
        accepted=self.core.add(s,a,r,n,discount,outcome=outcome,source='her' if source else 'real',
            episode=self.episode,stage=1)
        if accepted:self.routes[at]=self.current_route if route is None else int(route)
        return accepted
    def finish_episode(self,outcome,decisions):
        self.core.finish_episode(self.episode,1,outcome,metadata=dict(decisions=decisions,wave=1.,
            detected_boats=False,route_family=self.current_route))
        self._learning_pools=None
    def can_add_her(self,count):return self.core.can_add_her(count)
    def sample(self,batch,scene=None):
        if scene not in (None,0):raise ValueError('Only main is trainable')
        values=self.core.sample(batch)
        self.last_sample=deepcopy(self.core.sample_counts)
        self.last_sample.update(batch=batch,her=self.last_sample['her_source'],
            reserved_real_success=self.last_sample['success_rehearsal_count'],
            success_bank_size=sum(len(v['ids']) for v in self.core.success_archive.values()))
        return values[:5]
    def stats(self):
        return dict(size=self.size,capacity=self.core.capacity,her_size=self.core.her_size,
            her_pool_fraction=self.core.her_size/max(1,self.size),
            success_bank_size=sum(len(v['ids']) for v in self.core.success_archive.values()),
            success_bank_capacity=self.success_capacity,real_success_episodes=len(self.core.success_archive),
            real_added=sum(v for k,v in self.core.insert_counts.items() if k.startswith('real/')),
            her_added=sum(v for k,v in self.core.insert_counts.items() if k.startswith('her/')),
            last_sample=deepcopy(self.last_sample))
    def _pools(self):
        # Rebuild at episode boundaries, not once per optimizer step.
        if self._learning_pools is None:
            c=self.core;n=c.size;real=c.source[:n]==0;route=self.routes[:n]
            self._learning_pools=dict(
                terminals=[np.flatnonzero((c.bucket[:n]==bucket)&(c.source[:n]==source))
                           for bucket,source in ((0,0),(1,0),(2,0),(0,1))],
                detour={int(k):np.flatnonzero(real&(route==k)) for k in np.unique(route) if k>0},
                success={int(k):np.flatnonzero(real&(route==k)&(c.episode_outcome[:n]==1))
                         for k in np.unique(route) if k>0},
                recent=np.flatnonzero(real&(c.episode[:n]>self.learning.get('recent_after_episode',-1))&
                    (c.episode[:n]>=self.episode-self.learning.get('recent_episode_window',120)+1)))
        return self._learning_pools
    def sample_training(self,batch,scene=None):
        """Declared route/terminal mixture, unique IDs; no hidden PER weights.

        One eighth terminal anchors (four equal causes), one quarter successful
        detours, one quarter real detours, remainder legacy uniform/success mix.
        Empty strata fall back to the base sample without fabricating examples.
        """
        base=self.sample(batch,scene);c=self.core;base_indices=c.last_indices.copy()
        base_labels=c.last_labels
        base_ids=c.last_transition_ids.copy();pools=self._pools();chosen=[];used=set()
        def take(pool,count,valid=lambda i:True):
            if not len(pool) or count<=0:return
            # Avoid scanning every historical transition for each minibatch.
            wanted=count;attempts=0
            while wanted and attempts<4:
                draw=c.rng.choice(pool,min(len(pool),max(wanted*2,8)),replace=False)
                for index in draw:
                    index=int(index)
                    if index in used or not valid(index):continue
                    chosen.append(index);used.add(index);wanted-=1
                    if not wanted:break
                if len(draw)==len(pool):break
                attempts+=1
        def balanced(groups,count,success=False):
            available={k:v for k,v in groups.items() if len(v)}
            if not available:return
            keys=list(available);allocation=c.rng.multinomial(count,np.full(len(keys),1/len(keys)))
            for k,n in zip(keys,allocation):
                take(available[k],int(n),lambda i:c.source[i]==0 and self.routes[i]==k
                     and (not success or c.episode_outcome[i]==1))
        terminal_fraction=float(self.learning.get('terminal_fraction',.125))
        success_fraction=float(self.learning.get('successful_detour_fraction',.25))
        detour_fraction=float(self.learning.get('detour_fraction',.25))
        recent_fraction=float(self.learning.get('recent_real_fraction',0))
        if min(terminal_fraction,success_fraction,detour_fraction,recent_fraction)<0 or terminal_fraction+success_fraction+detour_fraction+recent_fraction>1:
            raise ValueError('Replay stratum fractions must be nonnegative and sum to at most one')
        terminal_each=int(batch*terminal_fraction)//4
        for pool,(bucket,source) in zip(pools['terminals'],((0,0),(1,0),(2,0),(0,1))):
            take(pool,terminal_each,lambda i:c.bucket[i]==bucket and c.source[i]==source)
        terminal_count=len(chosen)
        balanced(pools['success'],int(batch*success_fraction),success=True);successful_detour_count=len(chosen)-terminal_count
        balanced(pools['detour'],int(batch*detour_fraction));detour_count=len(chosen)-terminal_count-successful_detour_count
        before_recent=len(chosen)
        take(pools['recent'],int(batch*recent_fraction),lambda i:c.source[i]==0 and c.episode[i]>self.learning.get('recent_after_episode',-1)
             and c.episode[i]>=self.episode-self.learning.get('recent_episode_window',120)+1)
        recent_count=len(chosen)-before_recent
        fields=(c.states,c.actions,c.rewards,c.next_states,c.discounts)
        values=[np.asarray(field[chosen]).copy() for field in fields]
        selected_ids=set(map(int,c.transition_ids[chosen]))
        keep=[j for j,identity in enumerate(base_ids) if int(identity) not in selected_ids][:batch-len(chosen)]
        if len(keep)+len(chosen)!=batch:raise RuntimeError('Replay mixture lost unique samples')
        values=[np.concatenate((value,tensor[keep].numpy()),axis=0) for value,tensor in zip(values,base)]
        indices=np.r_[chosen,base_indices[keep]].astype(np.int64)
        ids=np.r_[c.transition_ids[chosen],base_ids[keep]]
        if len(np.unique(ids))!=batch:raise RuntimeError('Duplicate physical transition in learning mixture')
        order=c.rng.permutation(batch);indices=indices[order];ids=ids[order]
        labels={name:np.r_[getattr(c,name)[chosen],value[keep]][order] for name,value in base_labels.items()}
        s,a,r,n,d=[v[order] for v in values]
        nr,nn,nd,span=self.multistep(indices,r,n,d,int(self.learning.get('n_step',1)))
        buckets=labels['bucket'];sources=labels['source'];valid=indices>=0
        self.last_training_buckets=buckets;self.last_training_sources=sources
        c.last_transition_ids=ids;c.last_indices=indices
        real_success=(sources==0)&(labels['episode_outcome']==1)
        actual_bucket_counts={name:int((buckets==i).sum()) for i,name in enumerate(
            ('success','collision','timeout','encounter','her','ordinary'))}
        self.last_sample.update(actual_bucket_counts)
        self.last_sample.update(strategy='route_terminal_unique_mixture_v1',
            batch=batch,unique=batch,duplicate_count=0,
            terminal_reserved=terminal_count,successful_detour_reserved=successful_detour_count,
            detour_reserved=detour_count,recent_real_reserved=recent_count,base_remainder=len(keep),
            real_success=int(real_success.sum()),real=int((sources==0).sum()),
            her=int(sources.sum()),her_source=int(sources.sum()),
            success_rehearsal_count=int((~valid).sum()),reserved_real_success=int((~valid).sum()),
            source_episode_outcomes={name:int((labels['episode_outcome']==i).sum())
                                     for i,name in enumerate(('unfinished','success','collision','timeout'))},
            unique_source_episodes=len(set(zip(labels['stage'].tolist(),labels['episode'].tolist()))),
            terminal_counts={name:int(((buckets==b)&(sources==src)).sum())
                             for name,b,src in [('real_success',0,0),('collision',1,0),('timeout',2,0),('her_success',0,1)]},
            n_step_mean=float(span.mean()),n_step_max=int(span.max()),
            n_step_archived_one_step=int((~valid).sum()),
            sampling_objective='explicit unweighted route/terminal mixture; not uniform replay')
        return tuple(torch.from_numpy(v.copy()) for v in (s,a,r,n,d,nr,nn,nd))
    def multistep(self,indices,rewards,next_states,discounts,horizon):
        if not 1<=horizon<=20:raise ValueError('Invalid n-step horizon')
        c=self.core;at=indices.copy();active=at>=0
        total=rewards.copy();n=next_states.copy();d=discounts.copy();span=np.ones(len(at),np.int16)
        for _ in range(1,horizon):
            rows=np.flatnonzero(active&(d[:,0]>0))
            if not len(rows):break
            previous=at[rows];candidate=(previous+1)%c.capacity
            valid=candidate<c.size
            safe=candidate[valid];prior=previous[valid];rr=rows[valid]
            connected=(c.transition_ids[safe]==c.transition_ids[prior]+1)&(c.episode[safe]==c.episode[prior])&(c.source[safe]==c.source[prior])
            # Goal changes, HER prefix boundaries, discontinuous resets and stale
            # FIFO neighbours must never be joined into a return.
            connected &= np.max(np.abs(c.states[safe]-n[rr]),axis=1)<2e-6
            active[rows]=False;rr=rr[connected];safe=safe[connected]
            total[rr]+=d[rr]*c.rewards[safe];d[rr]*=c.discounts[safe]
            n[rr]=c.next_states[safe];at[rr]=safe;span[rr]+=1;active[rr]=True
        return total,n,d,span
    def state_dict(self):
        stats=self.stats()
        return dict(format_version=5,schema=SCHEMA,episode=self.episode,size=self.size,
            success_size=stats['success_bank_size'],her_added=stats['her_added'],
            core=self.core.state_dict(copy=False),learning=deepcopy(self.learning),
            routes=torch.from_numpy(self.routes[:self.size]),current_route=self.current_route)
    def load_state_dict(self,data):
        if data.get('format_version')!=5 or data.get('schema')!=SCHEMA or data.get('learning',{})!=self.learning:
            raise ValueError('Replay contract differs; use an audited migration')
        self.core.load_state_dict(data['core']);self.episode=int(data['episode'])
        self.routes[:self.size]=data['routes'].numpy();self.current_route=int(data['current_route']);self._learning_pools=None
    def close(self):pass  # RAM arrays are persisted atomically inside each checkpoint.
