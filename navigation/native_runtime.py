"""Packaged native runtime bridge for 40D navigation training."""
from simulation import LakeSession as BaseSession
from lake import config
class LakeSession(BaseSession):
    def __init__(self,*args,map_path=None,**kwargs):
        if map_path is not None: config.MAP=map_path
        super().__init__(*args,**kwargs)
