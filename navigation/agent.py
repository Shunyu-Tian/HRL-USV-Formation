"""EP300 TD3: local action envelope, executed-action Q, global logit penalty."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from observation import SIZE,SCHEMA,PREVIOUS_ACTION
from action_constraints import LOW,HIGH,ACTOR_SLEW,constrain_numpy,constrain_torch,project_torch

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(SIZE,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,2))
        self.register_buffer('low',torch.tensor(LOW))
        self.register_buffer('high',torch.tensor(HIGH))
        self.register_buffer('slew',torch.tensor(ACTOR_SLEW))
    def forward_with_logits(self,state):
        logits=self.net(state);previous=state[:,PREVIOUS_ACTION]*self.high
        low=torch.maximum(self.low,previous-self.slew);high=torch.minimum(self.high,previous+self.slew)
        return (high+low)/2+(high-low)/2*logits.tanh(),logits
    def forward(self,state):return self.forward_with_logits(state)[0]

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        def network():return nn.Sequential(nn.Linear(SIZE+2,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,1))
        self.q1=network();self.q2=network()
    def forward(self,s,a):
        x=torch.cat((s,a),1);return self.q1(x),self.q2(x)

class TD3:
    def __init__(self,config):
        self.cfg=config;self.options=config['td3'];self.actor=Actor();self.critic=Critic()
        self.actor_target=deepcopy(self.actor).requires_grad_(False)
        self.critic_target=deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=self.options['actor_learning_rate'])
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=self.options['critic_learning_rate'])
        self.updates=0
        self.terminal_mae_ema=None
    @torch.no_grad()
    def action(self,observation):return self.actor(torch.as_tensor(observation,dtype=torch.float32)[None,:])[0].numpy()
    def constrain(self,state,action):return constrain_numpy(state,action)
    def execute(self,state,action):return project_torch(state,constrain_torch(state,action))
    def update(self,replay,batch=512,scene=None,allow_actor=True):
        stratified=bool(getattr(replay,'learning',{}).get('enabled'))
        if stratified:s,a,r,n,discount,nr,multi_next,nd=replay.sample_training(batch,scene=scene)
        else:
            s,a,r,n,discount=replay.sample(batch,scene=scene);nr,multi_next,nd=r,n,discount
        with torch.no_grad():
            noise=torch.randn_like(a)*a.new_tensor(self.options['policy_noise'])
            clip=a.new_tensor(self.options['noise_clip']);noise=noise.clamp(-clip,clip)
            next_a=self.execute(n,self.actor_target(n)+noise)
            q1,q2=self.critic_target(n,next_a);target=r+discount*torch.minimum(q1,q2)
            # N-step returns follow recorded behaviour for at most one second.
            # They are an explicit biased off-policy auxiliary target, not a
            # claim that one-step TD3 and multi-step TD have identical objectives.
            next_na=self.execute(multi_next,self.actor_target(multi_next)+noise)
            nq1,nq2=self.critic_target(multi_next,next_na);ntarget=nr+nd*torch.minimum(nq1,nq2)
        q1,q2=self.critic(s,a)
        if not all(torch.isfinite(v).all() for v in (q1,q2,target,ntarget)):raise FloatingPointError('Nonfinite Q/target')
        q_abs=max(float(q1.detach().abs().max()),float(q2.detach().abs().max()))
        target_abs=max(float(target.abs().max()),float(ntarget.abs().max()))
        if max(target_abs,q_abs)>1000:raise FloatingPointError('Q/target exceeds 1000; inspect saved checkpoint')
        mix=float(self.options.get('n_step_loss_weight',0.)) if stratified else 0.
        one_loss=F.smooth_l1_loss(q1,target)+F.smooth_l1_loss(q2,target)
        multi_loss=F.smooth_l1_loss(q1,ntarget)+F.smooth_l1_loss(q2,ntarget)
        loss=(1-mix)*one_loss+mix*multi_loss
        terminal=discount[:,0]==0
        # Terminal returns are known (no bootstrap). Huber alone can suppress
        # correction of the rare, badly miscalibrated endpoint targets.
        anchor=q1.new_zeros(())
        if stratified and terminal.any():
            anchor=F.mse_loss(q1[terminal],r[terminal])+F.mse_loss(q2[terminal],r[terminal])
            loss=loss+self.options.get('terminal_anchor_weight',0.)*anchor
        self.critic_optimizer.zero_grad(set_to_none=True);loss.backward()
        cn=float(nn.utils.clip_grad_norm_(self.critic.parameters(),20,error_if_nonfinite=True));self.critic_optimizer.step()
        self.updates+=1
        metrics=dict(critic_loss=float(loss.detach()),critic_gradient_norm=cn,update=self.updates,
            q_abs_max=q_abs,target_abs_max=target_abs,q_mean=float(q1.detach().mean()),replay_sample=dict(replay.last_sample))
        if terminal.any():
            mae=float((q1.detach()[terminal]-r[terminal]).abs().mean())
            self.terminal_mae_ema=mae if self.terminal_mae_ema is None else .99*self.terminal_mae_ema+.01*mae
        healthy=self.terminal_mae_ema is None or self.terminal_mae_ema<=self.options.get('actor_terminal_mae_limit',float('inf'))
        metrics.update(critic_one_step_loss=float(one_loss.detach()),critic_multi_step_loss=float(multi_loss.detach()),
            critic_terminal_anchor_mse=float(anchor.detach()),
            critic_terminal_mae_ema=self.terminal_mae_ema,actor_frozen_for_value_health=not healthy,
            twin_gap_mean=float((q1.detach()-q2.detach()).abs().mean()))
        if stratified:
            metrics['terminal_mae']={}
            for name,b,src in [('real_success',0,0),('collision',1,0),('timeout',2,0),('her_success',0,1)]:
                mask=torch.from_numpy((replay.last_training_buckets==b)&(replay.last_training_sources==src))
                if mask.any():metrics['terminal_mae'][name]=float((q1.detach()[mask]-r[mask]).abs().mean())
        delayed=self.updates%self.options['policy_delay']==0
        if allow_actor and healthy and delayed:
            self.critic.requires_grad_(False)
            try:
                requested,logits=self.actor.forward_with_logits(s)
                td3_loss=-self.critic(s,self.execute(s,requested))[0].mean()
                regularizer=self.options['actor_logit_penalty']*logits.square().mean()
                actor_loss=td3_loss+regularizer
                self.actor_optimizer.zero_grad(set_to_none=True);actor_loss.backward()
                an=float(nn.utils.clip_grad_norm_(self.actor.parameters(),5,error_if_nonfinite=True));self.actor_optimizer.step()
            finally:self.critic.requires_grad_(True)
            metrics.update(actor_loss=float(actor_loss.detach()),actor_gradient_norm=an,
                actor_td3_loss=float(td3_loss.detach()),actor_logit_regularizer=float(regularizer.detach()))
        if delayed:
            # Critic calibration with a frozen Actor still advances both targets.
            with torch.no_grad():
                for online,target_net in ((self.actor,self.actor_target),(self.critic,self.critic_target)):
                    for p,t in zip(online.parameters(),target_net.parameters()):t.lerp_(p,self.options['tau'])
        if any(not torch.isfinite(p).all() for model in (self.actor,self.critic) for p in model.parameters()):
            raise FloatingPointError('Nonfinite parameters after optimizer update')
        return metrics
    def state_dict(self):
        return dict(schema=SCHEMA,observation_size=SIZE,updates=self.updates,td3_config=deepcopy(self.options),
            terminal_mae_ema=self.terminal_mae_ema,
            **{n:getattr(self,n).state_dict() for n in ('actor','critic','actor_target','critic_target','actor_optimizer','critic_optimizer')})
    def load_state_dict(self,data):
        if data['schema']!=SCHEMA or data['observation_size']!=SIZE or data.get('td3_config')!=self.options:
            raise ValueError('Policy schema/TD3 contract differs; old weights cannot load')
        for n in ('actor','critic','actor_target','critic_target','actor_optimizer','critic_optimizer'):getattr(self,n).load_state_dict(data[n])
        self.updates=int(data['updates'])
        self.terminal_mae_ema=data.get('terminal_mae_ema')
