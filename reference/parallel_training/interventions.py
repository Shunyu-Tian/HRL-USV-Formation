"""Isolated experimental interventions; original formation sources stay untouched."""
import hashlib,json,math
import numpy as np

SECTOR_EXTRA_DEG=0.
_ORIGINAL_SECTOR=None
_ORIGINAL_CONTRACT=None
INTERVENTION_CONTRACT={}

def configure_sector(extra_deg,apf=None):
    """Widen final parent intersection on BOTH sides; retain temporal +/-30deg."""
    global SECTOR_EXTRA_DEG,_ORIGINAL_SECTOR,_ORIGINAL_CONTRACT,INTERVENTION_CONTRACT
    import torch
    import formation.waypoints as w
    import formation.td3 as t
    import formation.safe_waypoints as s
    if _ORIGINAL_SECTOR is None:_ORIGINAL_SECTOR=w.parent_sector
    if _ORIGINAL_CONTRACT is None:_ORIGINAL_CONTRACT=t.TD3._action_contract
    SECTOR_EXTRA_DEG=float(extra_deg)
    assert SECTOR_EXTRA_DEG in (0.,10.)
    INTERVENTION_CONTRACT=dict(parent_sector_extra_each_side_deg=SECTOR_EXTRA_DEG,apf=apf)
    def widened(obs,roles):
        c,h=_ORIGINAL_SECTOR(obs,roles)
        return c,torch.clamp(h+math.radians(SECTOR_EXTRA_DEG),max=math.pi)
    w.parent_sector=t.parent_sector=s.parent_sector=widened
    def contract(self):
        return (*_ORIGINAL_CONTRACT(self),'sector10_apf_v2',json.dumps(INTERVENTION_CONTRACT,sort_keys=True))
    t.TD3._action_contract=contract

class LocalAPF:
    """Finite-range repulsive APF residual on frozen surge/yaw references.

    U(d)=.5*(1/d-1/d0)^2 within d0, otherwise0. Its bounded radial
    derivative produces a local repulsive vector from native ego LiDAR only.
    Navigation owns the nominal action; no target attraction replacement.
    """
    def __init__(self,settings):
        self.settings=dict(settings);self.d0=float(settings['range_m']);self.gain=float(settings['gain'])
        self.yaw_delta_max=float(settings.get('yaw_delta_max',.18))
        self.bearings=-np.pi+(np.arange(30)+.5)*2*np.pi/30
        self.reset()
    def reset(self):self.side=np.zeros(4);self.last_yaw_delta=np.zeros(4);self.previous_ranges=None
    def apply(self,nominal,ranges,indices=(1,2,3)):
        nominal=np.asarray(nominal,dtype=float);ranges=np.asarray(ranges,dtype=float)
        if nominal.shape!=(4,2) or ranges.shape!=(4,30) or not np.isfinite(ranges).all():raise ValueError('Expected native 4x30 lidar')
        result=nominal.copy();log=[]
        for i in indices:
            d=np.maximum(ranges[i],.35);active=d<self.d0
            # Do not react to distant or directly receding stern obstacles.
            active &= np.abs(self.bearings)<math.radians(110)
            magnitude=np.where(active,(1/d-1/self.d0)/d**2,0.)
            strength=float(np.max(magnitude,initial=0))
            if strength>0:
                unit=np.column_stack((np.cos(self.bearings),np.sin(self.bearings)))
                force=-(magnitude[:,None]*unit).sum(axis=0)/max(float(magnitude.sum()),1e-8)*strength
            else:force=np.zeros(2)
            front=np.abs(self.bearings)<=math.radians(72)
            front_range=float(ranges[i,front].min())
            # Bounded residual: zero outside finite-range field, no forced global path.
            # Finite near-field speed envelope supplements the steep potential
            # derivative, which was too weak until very late in v1. Lateral
            # returns do not force braking when their projection misses the bow.
            ahead=(np.cos(self.bearings)>0)&(np.abs(ranges[i]*np.sin(self.bearings))<.85)
            corridor=float(np.min(np.where(ahead,ranges[i],np.inf)))
            envelope=np.clip((self.d0-corridor)/(self.d0-.9),0,1)
            risk=float(np.clip(self.gain*max(envelope,max(0.,-force[0])),0,.9))
            lateral=float(force[1])
            if strength==0:self.side[i]=0
            elif self.side[i]==0:
                self.side[i]=np.sign(lateral) if abs(lateral)>.05*strength else -1.
            # Side latch avoids tiny scan asymmetries alternating the escape turn.
            direction=self.side[i] if abs(lateral)<.35*strength else np.sign(lateral)
            # Respect a committed turn from the frozen navigator. Opposing it
            # caused head-on regressions in the first native screening round.
            if abs(nominal[i,1])>.06:direction=np.sign(nominal[i,1])
            yaw_delta=direction*self.yaw_delta_max*np.clip(self.gain*strength,0,1)
            yaw_delta=float(np.clip(yaw_delta,self.last_yaw_delta[i]-.06,self.last_yaw_delta[i]+.06))
            if abs(nominal[i,1])>.06 and yaw_delta*nominal[i,1]<0:yaw_delta=0.
            if strength==0:yaw_delta=0.
            result[i,0]=nominal[i,0]*(1-risk)
            # Last-resort close-range braking, confined to immediate forward rays.
            emergency=corridor<.9
            if emergency:result[i,0]=0.
            result[i,1]=np.clip(nominal[i,1]+yaw_delta,-.45,.45)
            self.last_yaw_delta[i]=yaw_delta
            log.append(dict(boat=i+1,force=force.tolist(),risk=risk,front_range_m=front_range,corridor_range_m=(corridor if np.isfinite(corridor) else None),
                            yaw_delta_rad_s=yaw_delta,emergency=emergency,
                            intervened=bool(np.max(np.abs(result[i]-nominal[i]))>1e-6)))
        assert np.isfinite(result).all() and np.all((result[:,0]>=0)&(result[:,0]<=.600001))
        return result.astype(np.float32),log

def candidates():
    return [dict(name=f'apfv2_r{r:.1f}_g{g:.1f}',range_m=r,gain=g,yaw_delta_max=.12,version=2)
            for r in (1.8,2.4,3.0) for g in (.6,1.0)]
