"""State-dependent action envelopes. No lidar or obstacle-dependent speed cap."""
import numpy as np
import torch
from observation import PREVIOUS_ACTION

LOW = np.array([0., -.45], np.float32)
HIGH = np.array([.6, .45], np.float32)
EXECUTION_HIGH = np.array([.6, .45], np.float32)
ACTOR_SLEW = np.array([.14, .09], np.float32)
ENV_SLEW = np.array([.20, .14], np.float32)

def constrain_numpy(state, action):
    previous = np.asarray(state)[PREVIOUS_ACTION] * HIGH
    return np.clip(np.asarray(action, np.float32),
                   np.maximum(LOW, previous - ACTOR_SLEW),
                   np.minimum(HIGH, previous + ACTOR_SLEW)).astype(np.float32)

def project_numpy(previous, action):
    """Exactly the per-decision projection used by the native environment."""
    return np.clip(np.asarray(action, np.float32),
                   np.maximum(LOW, np.asarray(previous) - ENV_SLEW),
                   np.minimum(EXECUTION_HIGH, np.asarray(previous) + ENV_SLEW)).astype(np.float32)

def constrain_torch(state, action):
    previous = state[:, PREVIOUS_ACTION] * state.new_tensor(HIGH)
    low = torch.maximum(state.new_tensor(LOW), previous - state.new_tensor(ACTOR_SLEW))
    high = torch.minimum(state.new_tensor(HIGH), previous + state.new_tensor(ACTOR_SLEW))
    return torch.maximum(low, torch.minimum(high, action))

def project_torch(state, action):
    previous = state[:, PREVIOUS_ACTION] * state.new_tensor(HIGH)
    low = torch.maximum(state.new_tensor(LOW), previous - state.new_tensor(ENV_SLEW))
    high = torch.minimum(state.new_tensor(EXECUTION_HIGH), previous + state.new_tensor(ENV_SLEW))
    return torch.maximum(low, torch.minimum(high, action))
