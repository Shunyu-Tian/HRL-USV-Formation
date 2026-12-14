"""Native static scenes, 10 Hz direct velocity actions and 60 Hz PD physics."""
from pathlib import Path
import json
import math
import numpy as np

from native_runtime import LakeSession
from lake.hull import DRAFT
from lake.pd import DT,HeadingHoldController,forward_speed_mps
from sensors.lidar import process as process_scan
from observation import encode
from reward import calculate,transition_discount
from geodesic import GeodesicField,RetargetableGeodesic
from action_constraints import project_numpy
from paths import ROOT,OUT



def scenes():
    data=json.loads((ROOT/'configs/maps.json').read_text(encoding='utf-8'))
    return {s['id']:s for s in [data['main'],*data['benchmarks']]}


def make_gates(scene):
    if scene['id']!='channel':return []
    from shapely.geometry import LineString
    line=LineString(scene['channel_centerline']);result=[]
    for fraction in np.linspace(0,1,9):
        s=fraction*line.length;p=np.asarray(line.interpolate(s).coords[0])
        d=np.asarray(line.interpolate(min(line.length,s+.1)).coords[0])-np.asarray(line.interpolate(max(0,s-.1)).coords[0])
        d/=np.linalg.norm(d);normal=np.array([-d[1],d[0]])*scene['channel_width_m']/2
        result.append({'center':p,'direction':d,'a':p-normal,'b':p+normal})
    return result


class NativeSession(LakeSession):
    def __init__(self,scene,**kwargs):
        self.scene=scene
        kwargs.setdefault('waves',1.0);kwargs.setdefault('single_boat',True)
        kwargs.setdefault('camera',False);kwargs.setdefault('lidar',True)
        kwargs.setdefault('headless',True);kwargs.setdefault('fps_limit',0)
        kwargs.setdefault('window_size',(320,180))
        super().__init__(map_path=scene['map'],**kwargs)
    def _engine_arguments(self):return ['-benchmark','-fps=60','-LakeAggregateBuoyancy']
    def _scenario(self):
        spec=super()._scenario();spec['world']=self.scene['map'].rsplit('/',1)[1]
        spec['env_min']=[-450,-450,-15];spec['env_max']=[450,450,180]
        return spec


class StaticEnv:
    def __init__(self,scene,config):
        self.scene=scene;self.config=config;self.lake=None;self.episode_started=False
        self.goal=np.asarray(scene['goal'],float);self.gates=make_gates(scene)
        self.field=GeodesicField(OUT/'prepared/distance_fields'/(scene['id']+'.npz'))
        self.default_field=self.field;self.task_graph=None
        self.record_her=False
    def __enter__(self):self.lake=NativeSession(self.scene).__enter__();return self
    def __exit__(self,*args):
        if self.lake:self.lake.__exit__(*args)
    def _advance_gates(self,p0,p1):
        if self.gate_index>=len(self.gates):return
        from shapely.geometry import LineString
        movement=LineString([p0,p1])
        while self.gate_index<len(self.gates):
            g=self.gates[self.gate_index];before=(p0-g['center'])@g['direction'];after=(p1-g['center'])@g['direction']
            if before<=1e-6 and after>=-1e-6 and after>before and movement.intersects(LineString([g['a'],g['b']])):self.gate_index+=1
            else:break
    def reset(self,case):
        self._set_case_goal(case)
        if self.episode_started:self.lake.reset()
        self.episode_started=True;self.case=dict(case);self.elapsed=0.;self.steps=0;self.done=False
        self.previous_action=np.zeros(2,dtype=float)
        self.deadline=min(300.,max(30.,case.get('geodesic_m',80.)*2.5+20.))
        if case.get('official',False):self.deadline=300.
        self.controller=HeadingHoldController(None,0.,yaw_rate_deg_s=0.)
        self.scan_m=np.full(30,45.,np.float32);self.minimum_m=self.scan_m.copy()
        self.scan_age_ticks=0;self.gps=None;self.acceleration=np.zeros(2,np.float32)
        self.gate_index=int(case.get('prior_gates',0))
        yaw=case.get('yaw_deg',self.scene['start_yaw_deg'])
        pos=[case['x'],case['y'],-DRAFT];rotation=[0,0,yaw]
        agent=self.lake.env.agents['USV_01'];agent.teleport(pos,rotation);self.lake.step({})
        agent.set_physics_state(pos,rotation,[0,0,0],[0,0,0])
        for _ in range(120+round(float(case.get('phase_s',0.))*60)):
            state=self.lake.step({})['USV_01']
            if np.any(state['Collision']):raise RuntimeError('Registered spawn has native collision; no silent resampling')
        self.yaw=math.radians(float(state['Dynamics'][17]))
        for _ in range(12):
            state=self.lake.step({})['USV_01'];self._receive(state)
            if self.gps is not None and self.scan_age_ticks<6:break
        if self.gps is None:raise RuntimeError('GPS unavailable')
        self.last_position=np.asarray(state['Dynamics'][6:8],float).copy()
        return self._observation(state),self._info(state)
    def _set_case_goal(self,case):
        # The task changes; the goal encoding, sensors, PD and reward do not.
        goal=np.asarray(case.get('goal',self.scene['goal']),float)
        if goal.shape!=(2,) or not np.isfinite(goal).all():raise ValueError('Invalid task goal')
        if 'goal' in case:
            if self.scene['id']!='main' or not self.config['curriculum'].get('spatial_tasks',{}).get('enabled'):
                raise ValueError('Only main-map spatial training/probes may change a task goal')
            if self.task_graph is None:self.task_graph=RetargetableGeodesic(self.default_field)
            self.field=self.task_graph.for_goal(goal)
        else:self.field=self.default_field
        self.goal=goal.copy()
    def _receive(self,state):
        self.scan_age_ticks+=1
        imu=state.get('IMU')
        if imu is not None and np.asarray(imu).shape==(2,3) and np.isfinite(imu).all():
            self.yaw=math.remainder(self.yaw+float(imu[1,2])*DT,2*math.pi);self.acceleration=np.asarray(imu[0,:2],np.float32)
        gps=state.get('GPS')
        if gps is not None and np.isfinite(gps[:2]).all():self.gps=np.asarray(gps[:2],float).copy()
        if state.get('_lidar_captured',False):
            scan=process_scan(state['Lidar']);self.scan_m=scan.ranges_m;self.minimum_m=self.scan_m.copy()
            self.lidar_diagnostics=scan.diagnostics;self.scan_age_ticks=0
    def _observation(self,state):
        d=state['Dynamics']
        remaining=0. if self.elapsed>=self.deadline-1e-7 else self.deadline-self.elapsed
        return encode(self.scan_m,self.goal-self.gps,self.yaw,forward_speed_mps(d),float(d[14]),
            self.acceleration,self.previous_action,remaining)
    def _info(self,state):
        d=state['Dynamics'];p=np.asarray(d[6:8],float)
        distance,lookup=self.field.query(p)
        return {'distance_m':float(np.linalg.norm(self.goal-p)),'geodesic_distance_m':distance,'euclidean_distance_m':float(np.linalg.norm(self.goal-p)),
            'geodesic_lookup':lookup,'min_clearance_m':float(self.minimum_m.min()),
            'estimated_body_gap_m':float(self.minimum_m.min())-.5*math.hypot(1.2,.65),
            'speed_mps':forward_speed_mps(d),'yaw_rate_rad_s':float(d[14]),'position':p.tolist(),
            'goal_sensor_position':self.gps.tolist(),'goal_yaw_rad':float(self.yaw),
            'gates_passed':self.gate_index,'gates_required':len(self.gates),'waves':1.,'elapsed_s':self.elapsed,
            'lidar_diagnostics':getattr(self,'lidar_diagnostics',{}),'scan_age_diagnostic_ticks':self.scan_age_ticks,
            'control_kind':self.controller.control_kind,'scene':self.scene['id'],'task_goal':self.goal.tolist(),
            'controller_reference_mps':self.controller.speed_reference,
            'controller_reference_yaw_rate_rad_s':self.controller.yaw_rate_reference}
    def step(self,action):
        if self.done:raise RuntimeError('Reset after terminal')
        action=np.asarray(action,np.float32)
        if action.shape!=(2,) or not np.isfinite(action).all():raise ValueError('Invalid action')
        if np.any(action<np.array([0.,-.45],np.float32)) or np.any(action>np.array([.6,.45],np.float32)):raise ValueError('Action outside 0..0.6 m/s or yaw envelope')
        if self.scan_age_ticks>=60:raise RuntimeError('Lidar silent for 1 s: infrastructure fault; not a policy input')
        state=self.lake.state['USV_01'];before=self._info(state)
        previous_action=self.previous_action.copy()
        requested_action=action.copy()
        action=project_numpy(previous_action,action)
        # Next-state observations, including HER first-hit substeps, expose
        # this decision's executed reference, not the older reference.
        self.previous_action=action.astype(float)
        self.controller.set_velocity_target(float(action[0]),math.degrees(float(action[1])))
        collision=success=violation=False;trace=[];her_substeps=[]
        for _ in range(6):
            cmd=self.controller.update(state['Dynamics'],DT)
            state=self.lake.step({'USV_01':[cmd.left_n,cmd.right_n]})['USV_01']
            self.elapsed+=DT;self._receive(state);p=np.asarray(state['Dynamics'][6:8],float)
            self._advance_gates(self.last_position,p);self.last_position=p.copy()
            collision=bool(np.any(state['Collision']));arrived=np.linalg.norm(self.goal-p)<.5
            violation=bool(arrived and not collision and self.gate_index<len(self.gates))
            success=bool(arrived and not collision and not violation)
            trace.append([float(p[0]),float(p[1]),cmd.left_n,cmd.right_n])
            if self.record_her:
                her_substeps.append(dict(position=p.tolist(),goal_sensor_position=self.gps.tolist(),goal_yaw_rad=float(self.yaw),
                    min_clearance_m=float(self.minimum_m.min()),elapsed_s=self.elapsed,collision=collision,
                    yaw_rate_rad_s=float(state['Dynamics'][14]),
                    observation=self._observation(state)))
            if collision or success or violation or self.elapsed>=self.deadline-1e-7:break
        self.steps+=1;timeout=self.elapsed>=self.deadline-1e-7 and not(collision or success or violation)
        terminated=collision or success or violation or timeout;self.done=terminated;after=self._info(state)
        applied_reference=np.array([self.controller.speed_reference,self.controller.yaw_rate_reference],dtype=float)
        discount=transition_discount(self.config.get('gamma',.999),len(trace),terminated)
        terms=calculate(before,after,len(trace)*DT,discount=discount,success=success,collision=collision,timeout=timeout,
            route_violation=violation,action=applied_reference,previous_action=previous_action,config=self.config.get('reward'))
        after.update(success=success,collision=collision,timeout=timeout,route_violation=violation,reward_terms=terms,
            terminated=terminated,truncated=False,requested_action=requested_action.tolist(),
            action=applied_reference.tolist(),pd_reference_action=applied_reference.tolist(),
            previous_action=previous_action.tolist(),
            physics_trace=trace,discount=discount)
        self.previous_action=applied_reference.copy()
        if self.record_her:after['_her_substeps']=her_substeps
        return self._observation(state),terms['total'],self.done,after
