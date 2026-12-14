"""40 static features; old goal/history semantics, PD without PI states."""
import math
import numpy as np
from sensors.lidar import process as process_lidar,encode_ranges
SIZE=40
MAX_SPEED=.6
MAX_YAW_RATE=.45
LIDAR_SECTORS=30
GOAL=slice(30,33)
MOTION=slice(33,35)
PREVIOUS_ACTION=slice(35,37)
ACCELERATION=slice(37,39)
REMAINING_TIME=39
SCHEMA='static_v21_40_pd_ep300_slew_finite_horizon_v1'

def goal_feature(delta_world,yaw_rad):
    delta=np.asarray(delta_world,dtype=float);d=float(np.linalg.norm(delta))
    c,s=math.cos(yaw_rad),math.sin(yaw_rad)
    return np.array([d/(d+8.),(c*delta[0]+s*delta[1])/max(d,.5),
                     (-s*delta[0]+c*delta[1])/max(d,.5)],np.float32)

def reduce_lidar(points):return process_lidar(points).ranges_m

def encode(scan,goal_delta,yaw,u,r,acceleration,previous_action,remaining_seconds):
    value=np.concatenate((encode_ranges(scan),goal_feature(goal_delta,yaw),
        np.clip([u/MAX_SPEED,r/MAX_YAW_RATE],-2,2),
        np.asarray(previous_action)/[MAX_SPEED,MAX_YAW_RATE],
        np.clip(np.asarray(acceleration)/5.,-2,2),
        [np.clip(remaining_seconds/300.,0,1)])).astype(np.float32)
    if value.shape!=(SIZE,) or not np.isfinite(value).all():raise ValueError('Invalid 40D observation')
    return value
