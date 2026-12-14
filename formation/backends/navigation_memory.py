"""Per-vessel 40D sensor memory; no legacy observation padding."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from lake.pd import DT, HeadingHoldController, forward_speed_mps
from sensors.lidar import process as process_scan
from observation import encode

source=Path(__file__).resolve().parents[2]/'navigation/environment.py'
tree=ast.parse(source.read_text('utf-8'))
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='StaticEnv')
methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('_receive','_observation')]
scope=dict(np=np,math=math,DT=DT,process_scan=process_scan,encode=encode,forward_speed_mps=forward_speed_mps)
exec(compile(ast.fix_missing_locations(ast.Module(body=methods,type_ignores=[])),str(source),'exec'),scope)

class NavigationMemory:
    _receive=scope['_receive']
    _observation=scope['_observation']
    def __init__(self,settings,position,yaw):
        self.goal=np.asarray(position,float).copy()
        self.gps=np.asarray(position,float).copy()
        self.start_xy=self.gps.copy();self.yaw=float(yaw)
        self.elapsed=0.;self.deadline=500.;self.acceleration=np.zeros(2,np.float32)
        self.previous_action=np.zeros(2,np.float32)
        self.scan_m=np.full(30,45.,np.float32);self.minimum_m=self.scan_m.copy()
        self.scan_age_ticks=0;self.gps_received=False
        self.scan_history=SimpleNamespace(samples=0)
        self.controller=HeadingHoldController(None,0.,yaw_rate_deg_s=0.)
    @property
    def gps_xy(self):return self.gps
    @property
    def yaw_est_rad(self):return self.yaw
    def receive_native(self,sample):
        self._receive(sample)
        self.elapsed+=DT
        self.gps_received |= sample.get('GPS') is not None
        self.scan_history.samples+=int(sample.get('_lidar_captured',False))
    def observation(self,dynamics,rate_scale):return self._observation({'Dynamics':dynamics})
