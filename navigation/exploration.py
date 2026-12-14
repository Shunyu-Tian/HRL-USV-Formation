"""EP300 physical-unit AR(1) exploration, reset to zero each episode."""
from copy import deepcopy
import math
import numpy as np

class CorrelatedNoise:
    def __init__(self,config,seed=23):
        self.cfg=dict(config);self.rng=np.random.default_rng(seed+404);self.value=np.zeros(2)
        self.rho=float(self.cfg['rho']);self.last={}
        if not 0<=self.rho<1:raise ValueError('Invalid exploration correlation')
    def reset(self):self.value=np.zeros(2);self.last={}
    def sigma(self,stage,stage_count):
        fraction=np.clip(stage/max(1,stage_count-1),0,1)
        return np.asarray(self.cfg['initial_std'])+(np.asarray(self.cfg['final_std'])-self.cfg['initial_std'])*fraction
    def apply(self,action,stage,stage_count,goal_distance):
        sigma=self.sigma(stage,stage_count)
        self.value=self.rho*self.value+math.sqrt(1-self.rho*self.rho)*self.rng.normal(0,sigma,2)
        taper=float(np.interp(goal_distance,[3.,8.],[.25,.5]))
        delta=self.value*taper
        self.last=dict(rho=self.rho,physical_std=(sigma*taper).tolist(),near_goal_multiplier=taper,delta=delta.tolist())
        # Actor.constrain is applied by the caller after exploration.
        return (np.asarray(action)+delta).astype(np.float32)
    def state_dict(self):return dict(config=self.cfg,value=self.value.copy(),rng=deepcopy(self.rng.bit_generator.state))
    def load_state_dict(self,data):
        if data['config']!=self.cfg:raise ValueError('Exploration schedule differs')
        self.value=np.asarray(data['value'],float).copy();self.rng.bit_generator.state=deepcopy(data['rng'])
