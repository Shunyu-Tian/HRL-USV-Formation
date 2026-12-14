"""Direct-setpoint PD: no integral and no reference slew.

Production controller, validated in paired native reviews. Keep the same
drag feedforward, measured-derivative filtering and physical thrust bounds.
"""
from dataclasses import dataclass
import math

DT=1./60.

def clamp(value,low,high):return max(low,min(high,value))

def forward_speed_mps(dynamics):
    yaw=math.radians(float(dynamics[17]))
    return float(dynamics[3])*math.cos(yaw)+float(dynamics[4])*math.sin(yaw)

@dataclass(frozen=True)
class PDGains:
    speed_kp:float=52.
    speed_kd:float=4.
    yaw_kp:float=14.
    yaw_kd:float=.4
    derivative_tau_s:float=.16
    maximum_reference_mps:float=.6
    heading_kp:float=1.5

@dataclass(frozen=True)
class ControlSample:
    left_n:float
    right_n:float
    speed_mps:float
    yaw_deg:float
    heading_error_deg:float
    yaw_rate_deg_s:float
    target_yaw_rate_deg_s:float

class HeadingHoldController:
    control_kind='pd_direct_setpoint_v1'
    def __init__(self,heading_deg,speed_mps,yaw_rate_deg_s=None,gains=None):
        if (heading_deg is None)==(yaw_rate_deg_s is None):raise ValueError('Select heading or yaw-rate mode')
        self.gains=gains or PDGains()
        if not all(math.isfinite(v) and v>=0 for v in vars(self.gains).values()):raise ValueError('Invalid gains')
        if self.gains.derivative_tau_s<=0 or not 0<self.gains.maximum_reference_mps<=.6:raise ValueError('Invalid filter/ceiling')
        self.heading_deg=heading_deg
        if heading_deg is not None and not math.isfinite(heading_deg):raise ValueError('Invalid heading')
        self._validate(speed_mps,yaw_rate_deg_s or 0.)
        self.speed_mps=min(.6,float(speed_mps));self.yaw_rate_deg_s=yaw_rate_deg_s
        self.speed_reference=0.;self.yaw_rate_reference=0.  # Diagnostics, overwritten directly every tick.
        self.speed_derivative=0.;self.yaw_rate_derivative=0.
        self._previous_speed=None;self._previous_rate=None
    @staticmethod
    def _validate(speed,rate):
        if not math.isfinite(speed) or not 0<=speed<=.6+1e-7:raise ValueError('Speed outside envelope')
        if not math.isfinite(rate) or abs(math.radians(rate))>.45+1e-7:raise ValueError('Rate outside envelope')
    def set_velocity_target(self,speed_mps,yaw_rate_deg_s):
        if self.heading_deg is not None:raise ValueError('Not yaw-rate mode')
        self._validate(speed_mps,yaw_rate_deg_s)
        self.speed_mps=min(.6,float(speed_mps));self.yaw_rate_deg_s=float(yaw_rate_deg_s)
    def update(self,dynamics,dt=DT):
        if len(dynamics)!=18 or not math.isfinite(dt) or dt<=0:raise ValueError('Invalid dynamics/clock')
        g=self.gains;u=forward_speed_mps(dynamics);r=float(dynamics[14]);yaw=float(dynamics[17])
        if not all(map(math.isfinite,(u,r,yaw))):raise ValueError('Invalid feedback')
        if self._previous_speed is not None:
            alpha=1.-math.exp(-dt/g.derivative_tau_s)
            self.speed_derivative+=alpha*((u-self._previous_speed)/dt-self.speed_derivative)
            self.yaw_rate_derivative+=alpha*((r-self._previous_rate)/dt-self.yaw_rate_derivative)
        self._previous_speed=u;self._previous_rate=r
        error=(self.heading_deg-yaw+180.)%360.-180. if self.heading_deg is not None else 0.
        rr=clamp(g.heading_kp*math.radians(error),-.45,.45) if self.heading_deg is not None else clamp(math.radians(self.yaw_rate_deg_s),-.45,.45)
        ur=min(self.speed_mps,g.maximum_reference_mps)
        self.speed_reference=ur;self.yaw_rate_reference=rr
        common=.5*(5.*ur+10.*ur*abs(ur))+g.speed_kp*(ur-u)-g.speed_kd*self.speed_derivative
        differential=(2.*rr+2.*rr*abs(rr))/.49+g.yaw_kp*(rr-r)-g.yaw_kd*self.yaw_rate_derivative
        differential=clamp(differential,-6.,6.)
        common=clamp(common,-8.+abs(differential),12.-abs(differential))
        return ControlSample(common-differential,common+differential,u,yaw,error,math.degrees(r),math.degrees(rr))
