"""Two achieved goals per real episode; exact native substep success semantics."""
from copy import deepcopy
import numpy as np
from observation import GOAL,goal_feature
from reward import calculate,transition_discount

def relabel_observation(observation,snapshot,goal):
    result=np.asarray(observation,np.float32).copy()
    result[GOAL]=goal_feature(np.asarray(goal)-snapshot['goal_sensor_position'],snapshot['goal_yaw_rad'])
    return result

def compact(info):
    return {k:deepcopy(info[k]) for k in ['position','goal_sensor_position','goal_yaw_rad','min_clearance_m','elapsed_s','yaw_rate_rad_s']}

class Hindsight:
    def __init__(self,config,seed=23):
        self.cfg=config;self.options=config.get('her',{});self.rng=np.random.default_rng(seed+606)
        self.episodes=0;self.generated=0;self.goals=0;self.skipped_goals=0;self.graph=None;self.route_geometry=None

    def attach(self,field,route_geometry=None):self.route_geometry=route_geometry

    def collect(self,s,a,reward,n,before,after,substeps):
        if after['scene']!='main':raise ValueError('HER may only use main-map training episodes')
        return dict(s=np.asarray(s,np.float32).copy(),a=np.asarray(a,np.float32).copy(),reward=float(reward),
            reward_action=np.asarray(after['pd_reference_action'],dtype=float).copy(),
            previous_action=np.asarray(after['previous_action'],dtype=float).copy(),
            n=np.asarray(n,np.float32).copy(),before=compact(before),after=compact(after),substeps=substeps,
            discount=float(after['discount']),success=bool(after['success']),collision=bool(after['collision']),
            route_violation=bool(after['route_violation']),timeout=bool(after['timeout']))

    def select_goals(self,episode):
        if not episode:return []
        candidates=[t for t in episode if not t['collision'] and not t['route_violation']]
        wanted=self.options.get('goals_per_episode',2)
        selected=self.rng.choice(len(candidates),min(wanted,len(candidates)),replace=False)
        start=np.asarray(episode[0]['before']['position']);chosen=[]
        for index in selected:
            p=np.asarray(candidates[int(index)]['after']['position'])
            if np.linalg.norm(p-start)<=self.cfg.get('goal_radius_m',.5):
                self.skipped_goals+=1;continue
            chosen.append(p.copy())
        return chosen

    def relabel(self,episode,goal):
        result=[];radius=self.cfg.get('goal_radius_m',.5)
        for t in episode:
            before=t['before']
            if np.linalg.norm(np.asarray(before['position'])-goal)<radius:break
            substeps=t['substeps']
            if not substeps:raise ValueError('HER requires recorded native substeps')
            hit=None
            for i,snapshot in enumerate(substeps):
                collision=bool(snapshot.get('collision',False));reached=np.linalg.norm(np.asarray(snapshot['position'])-goal)<radius
                if collision or reached:hit=(i,snapshot,reached and not collision,collision);break
            if hit is not None:
                i,after,success,collision=hit;ticks=i+1;next_observation=after['observation'];truncated=False
            else:
                after=t['after'];success=False;collision=t['collision'];ticks=len(substeps);next_observation=t['n']
                truncated=t['timeout']
            if t['route_violation']:raise ValueError('Channel tasks are not eligible for main-map HER')
            discount=transition_discount(self.cfg.get('gamma',.999),ticks,success or collision or truncated)
            b=dict(before,distance_m=float(np.linalg.norm(np.asarray(before['position'])-goal)));n=dict(after,distance_m=float(np.linalg.norm(np.asarray(after['position'])-goal)))
            terms=calculate(b,n,ticks/60.,discount=discount,success=success,collision=collision,timeout=truncated,
                action=t['reward_action'],previous_action=t['previous_action'],config=self.cfg.get('reward'))
            result.append(dict(s=relabel_observation(t['s'],before,goal),a=t['a'].copy(),r=terms['total']*self.cfg['reward_scale'],
                n=relabel_observation(next_observation,after,goal),discount=discount,scene=0,source=1,success=success,collision=collision,
                truncated=truncated,terms=terms,ticks=ticks,position=after['position']))
            if success or collision or truncated:break
        return result if result and result[-1]['discount']==0 else []

    def add_episode(self,episode,replay):
        goals=self.select_goals(episode);proof=[];added=0
        for goal in goals:
            route=self.route_geometry.classify(episode[0]['before']['position'],goal) if self.route_geometry else dict(route_class='direct',route_family='unknown')
            transitions=self.relabel(episode,goal)
            if not replay.can_add_her(len(transitions)):
                proof.append(dict(goal=goal.tolist(),transitions=0,capacity_skipped=len(transitions)))
                continue
            for t in transitions:
                outcome='success' if t['success'] else 'collision' if t['collision'] else 'timeout' if t['truncated'] else 'ordinary'
                accepted=replay.add(**{k:t[k] for k in ['s','a','r','n','discount','scene','source']},
                    outcome=outcome,route=route.get('route_code',0))
                if not accepted:raise RuntimeError('HER prefix capacity contract changed during insertion')
            added+=len(transitions)
            proof.append(dict(goal=goal.tolist(),transitions=len(transitions),success=bool(transitions and transitions[-1]['success']),
                terminal_physics_ticks=transitions[-1]['ticks'] if transitions else None,**route))
        self.episodes+=1;self.goals+=len(goals);self.generated+=added
        return dict(goals=proof,transitions=added,dijkstra_solves=0,skipped=max(0,self.options.get('goals_per_episode',2)-len(goals)))

    def state_dict(self):return dict(rng=deepcopy(self.rng.bit_generator.state),episodes=self.episodes,generated=self.generated,goals=self.goals,skipped_goals=self.skipped_goals)
    def load_state_dict(self,data):
        self.rng.bit_generator.state=deepcopy(data['rng'])
        for k in ['episodes','generated','goals','skipped_goals']:setattr(self,k,int(data[k]))
