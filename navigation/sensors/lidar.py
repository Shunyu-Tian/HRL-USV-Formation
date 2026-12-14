"""Conservative 360 degree, 30 sector minima from native Nx5 point clouds.

No return is averaged with far background. Empty sectors are max range.
The policy retains the established 10 m feature horizon; raw 45 m ranges
remain available to diagnostics. Scan age is an infrastructure diagnostic.
"""
from dataclasses import dataclass
import math
import numpy as np

SECTORS=30
RANGE_M=45.0


@dataclass(frozen=True)
class Scan:
    ranges_m: np.ndarray
    counts: np.ndarray
    diagnostics: dict


def process(points):
    cloud=np.asarray(points)
    if cloud.ndim!=2 or cloud.shape[1]!=5:raise ValueError('Expected native lidar Nx5')
    ranges=np.full(SECTORS,RANGE_M,dtype=np.float32)
    counts=np.zeros(SECTORS,dtype=np.int32)
    distance=np.hypot(cloud[:,0],cloud[:,1])
    valid=np.isfinite(cloud).all(1)&(cloud[:,2]>=-.55)&(cloud[:,2]<=1.)&(distance>=.1)&(distance<=RANGE_M)
    bearing=np.arctan2(cloud[valid,1],cloud[valid,0])
    sectors=np.floor((bearing/(2*math.pi)+.5)*SECTORS).astype(int)%SECTORS
    np.minimum.at(ranges,sectors,distance[valid])
    np.add.at(counts,sectors,1)
    return Scan(ranges,counts,{'points':len(cloud),'accepted':int(valid.sum()),
        'occupied_sectors':int(np.count_nonzero(counts)),'full_fov_deg':360,
        'range_m':RANGE_M,'feature_horizon_m':10.,'height_band_local_m':[-.55,1.]})


def encode_ranges(ranges):
    return np.clip(np.asarray(ranges,dtype=np.float32)/10.-1.,-1.,0.)
