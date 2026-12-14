"""Immutable physical USV identities and the initial front-of-fleet rule."""

import numpy as np


VESSEL_NAMES = tuple(f"USV_{i:02d}" for i in range(1, 5))
LEADER_ID = 1


def frontmost_vehicle_id(poses):
    """Return the unique foremost physical ID along the initial leader heading.

    This is checked only at spawn. AHC keeps vehicle 1 as the leader while
    nonleader ranks, deputy identity and parent sets are rebuilt each cycle.
    """
    poses = np.asarray(poses, dtype=float)
    if poses.shape != (4, 3) or not np.isfinite(poses).all():
        raise ValueError("Four finite [x,y,yaw_rad] initial poses are required")
    direction = np.array([np.cos(poses[0, 2]), np.sin(poses[0, 2])])
    projection = poses[:, :2] @ direction
    winner = int(np.argmax(projection))
    if np.count_nonzero(np.isclose(projection, projection[winner], atol=1e-6, rtol=0)) != 1:
        raise ValueError("Initial fleet has no unique foremost USV")
    return winner + 1
