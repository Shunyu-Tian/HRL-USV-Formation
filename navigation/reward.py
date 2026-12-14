"""EP300 static reward, using current speed units and executed PD references.

The restored softplus difference is not discounted policy-invariant shaping.
"""
import math
from observation import MAX_SPEED,MAX_YAW_RATE
DEFAULTS=dict(goal_progress_weight=10.,clearance_potential_weight=.5,
    safe_distance_m=1.5,potential_steepness=10.,time_cost_per_second=.5,
    yaw_cost_per_second=.1,action_change_weight=.05,
    action_change_scale=(MAX_SPEED,MAX_YAW_RATE),
    success=300.,collision=-300.,timeout=-30.,route_violation=-300.)

def potential(clearance,weight=1.,safe_distance_m=1.5,steepness=10.):
    x=steepness*(safe_distance_m-float(clearance))
    return float(weight)*2.*(max(x,0.)+math.log1p(math.exp(-abs(x))))

def transition_discount(gamma,physics_ticks,terminated):
    if not 0<gamma<1 or not 1<=physics_ticks<=6:raise ValueError('Invalid transition clock')
    return 0. if terminated else float(gamma**(physics_ticks/6.))

def calculate(before,after,dt,*,discount,success=False,collision=False,timeout=False,
              route_violation=False,action=None,previous_action=None,config=None):
    if not 0<dt<=.101 or not 0<=discount<=1:raise ValueError('Invalid reward duration/discount')
    if sum(map(bool,(success,collision,route_violation,timeout)))>1:raise ValueError('Exclusive terminal causes required')
    if (success or collision or route_violation or timeout) and discount!=0:
        raise ValueError('Finite-horizon terminal must not bootstrap')
    weights=dict(DEFAULTS,**(config or {}));rate=float(after['yaw_rate_rad_s'])
    if action is None or previous_action is None or len(action)!=2 or len(previous_action)!=2:
        raise ValueError('Current and previous executed actions are required')
    scale=weights['action_change_scale']
    if len(scale)!=2 or any(not math.isfinite(float(v)) or float(v)<=0 for v in scale):raise ValueError('Invalid scale')
    delta=[(float(a)-float(p))/float(s) for a,p,s in zip(action,previous_action,scale)]
    def phi(info):
        return potential(info['min_clearance_m'],weights['clearance_potential_weight'],
                         weights['safe_distance_m'],weights['potential_steepness'])
    d0,d1=(max(0.,float(info['distance_m'])-.5) for info in (before,after))
    result=dict(goal_progress=weights['goal_progress_weight']*(d0-d1),
        static_potential=phi(before)-phi(after),time=-weights['time_cost_per_second']*dt,
        yaw=-weights['yaw_cost_per_second']*dt*(rate/MAX_YAW_RATE)**2,
        action_change=-weights['action_change_weight']*math.hypot(*delta),
        success=weights['success'] if success else 0.,collision=weights['collision'] if collision else 0.,
        timeout=weights['timeout'] if timeout else 0.,route_violation=weights['route_violation'] if route_violation else 0.)
    result['total']=sum(result.values())
    if not all(math.isfinite(v) for v in result.values()):raise FloatingPointError('Nonfinite reward')
    return result
