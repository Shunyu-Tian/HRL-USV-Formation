"""Independent upper-layer TD3; never imports or changes navigation optimizers."""

from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .waypoints import bounded_sector_noise, parent_sector


@dataclass(frozen=True)
class TD3Settings:
    gamma: float
    tau: float
    actor_lr: float
    critic_lr: float
    policy_delay: int
    target_noise_m: float
    noise_clip_m: float
    hidden_width: int

    def __post_init__(self):
        if not 0 < self.gamma < 1 or not 0 < self.tau < 1:
            raise ValueError("gamma and tau must be in (0,1)")
        if type(self.policy_delay) is not int or self.policy_delay < 2:
            raise ValueError("The manuscript requires an integer policy delay >=2")
        if type(self.hidden_width) is not int or self.hidden_width < 1:
            raise ValueError("hidden_width must be a positive integer")
        if any(not np.isfinite(v) or v <= 0 for v in
               (self.actor_lr, self.critic_lr, self.target_noise_m, self.noise_clip_m)):
            raise ValueError("Learning rates and noise parameters must be positive and finite")


def neural_input_scale(obs_dim):
    # Fixed unit scaling for neural features only. Parent-sector geometry and
    # safety projection continue receiving the original physical observations.
    values = [1/45]*30 + [1/60,1/60,1/np.pi,1.,1.,1.]
    if obs_dim == 45:
        values += [1/5,1/5,1.]
    elif obs_dim != 42:
        raise ValueError("Expected the original 42D or constrained 45D observation")
    values += [1/12]*4 + [1.,1.]
    return torch.tensor(values,dtype=torch.float32)


class WaypointActor(nn.Module):
    def __init__(self, obs_dim, low, high, width, role_conditioned, radius_min, radius_max):
        super().__init__()
        self.role_conditioned = role_conditioned
        self.register_buffer("input_scale", neural_input_scale(obs_dim))
        self.radius_min, self.radius_max = radius_min, radius_max
        self.encoder = nn.Sequential(nn.Linear(obs_dim, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(width, 2) for _ in range(2 if role_conditioned else 1)])
        for head in self.heads:
            nn.init.uniform_(head.weight, -0.003, 0.003)
            nn.init.zeros_(head.bias)
        self.register_buffer("midpoint", torch.tensor((low + high) / 2, dtype=torch.float32))
        self.register_buffer("half_span", torch.tensor((high - low) / 2, dtype=torch.float32))

    def forward(self, obs, roles=None):
        latent = self.encoder(obs * self.input_scale)
        if self.role_conditioned:
            if roles is None or roles.shape != (len(obs),):
                raise ValueError("One D/F role index is required per observation")
            if torch.any((roles < 0) | (roles > 1)):
                raise ValueError("Invalid nonleader role index")
            # Execute only selected heads. Inactive heads keep grad=None, so Adam
            # momentum cannot update a head with no samples in this minibatch.
            logits = latent.new_zeros((len(obs), 2))
            for role, head in enumerate(self.heads):
                mask = roles == role
                if mask.any():
                    logits[mask] = head(latent[mask])
        else:
            logits = self.heads[0](latent)
        unit = torch.tanh(logits)
        radius = self.radius_min + (self.radius_max-self.radius_min)*(unit[:,0]+1)/2
        if self.role_conditioned:
            center, half_width = parent_sector(obs, roles)
            angle = center + half_width * unit[:, 1]
        else:
            angle = torch.pi * unit[:, 1]
        return torch.stack((radius*torch.cos(angle), radius*torch.sin(angle)),dim=-1)


class TwinCritic(nn.Module):
    def __init__(self, obs_dim, width, role_conditioned):
        super().__init__()
        self.role_conditioned = role_conditioned
        self.register_buffer("input_scale", neural_input_scale(obs_dim))
        size = obs_dim + 2 + (2 if role_conditioned else 0)
        def network():
            return nn.Sequential(nn.Linear(size, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        self.q1, self.q2 = network(), network()

    def features(self, obs, roles, action):
        inputs = [obs * self.input_scale, action / 5.0]
        if self.role_conditioned:
            inputs.append(F.one_hot(roles, num_classes=2).to(obs.dtype))
        return torch.cat(inputs, dim=-1)

    def forward(self, obs, roles, action):
        x = self.features(obs, roles, action)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    """Shared nonleader replay retains both CURRENT and NEXT roles."""

    FIELDS = ("obs", "roles", "actions", "rewards", "next_obs", "next_roles", "terminated")

    def __init__(self, capacity, obs_dim, seed):
        if capacity < 1 or obs_dim < 1:
            raise ValueError("Invalid replay dimensions")
        self.capacity, self.obs_dim = int(capacity), int(obs_dim)
        self.size = self.position = 0
        self.rng = np.random.default_rng(seed)
        self.arrays = {
            "obs": np.zeros((capacity, obs_dim), np.float32),
            "roles": np.zeros(capacity, np.int64),
            "actions": np.zeros((capacity, 2), np.float32),
            "rewards": np.zeros((capacity, 1), np.float32),
            "next_obs": np.zeros((capacity, obs_dim), np.float32),
            "next_roles": np.zeros(capacity, np.int64),
            "terminated": np.zeros((capacity, 1), np.float32),
        }

    def add(self, obs, role, action, reward, next_obs, next_role, terminated):
        if role not in (0, 1) or next_role not in (0, 1):
            raise ValueError("Role indices must be D=0 or F=1; leader uses dummy 0")
        if not isinstance(terminated, (bool, np.bool_)):
            raise ValueError("Pass true termination as a bool, never success codes or timeouts")
        values = (obs, role, action, [reward], next_obs, next_role, [float(terminated)])
        for name, value in zip(self.FIELDS, values):
            a = np.asarray(value, dtype=self.arrays[name].dtype)
            if a.shape != self.arrays[name].shape[1:] or not np.isfinite(a).all():
                raise ValueError(f"Invalid transition field {name}")
        for name, value in zip(self.FIELDS, values):
            self.arrays[name][self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        if batch_size < 1 or self.size < batch_size:
            raise ValueError("Not enough replay entries")
        indices = self.rng.integers(self.size, size=batch_size)
        return {k: torch.as_tensor(v[indices], device=device) for k, v in self.arrays.items()}

    def state_dict(self):
        return dict(capacity=self.capacity, obs_dim=self.obs_dim, size=self.size,
                    position=self.position, rng=self.rng.bit_generator.state,
                    arrays={k: torch.from_numpy(v[:self.size].copy()) for k, v in self.arrays.items()})

    def load_state_dict(self, state):
        if (state["capacity"], state["obs_dim"]) != (self.capacity, self.obs_dim):
            raise ValueError("Replay contract changed")
        size, pos = state["size"], state["position"]
        if not 0 <= size <= self.capacity or not 0 <= pos < self.capacity:
            raise ValueError("Invalid saved replay counters")
        if size < self.capacity and pos != size:
            raise ValueError("Invalid partially filled replay position")
        for k, v in state["arrays"].items():
            a = v.cpu().numpy()
            if a.shape != self.arrays[k][:size].shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid replay payload {k}")
            self.arrays[k][:size] = a
        if set(state["arrays"]) != set(self.arrays):
            raise ValueError("Missing replay fields")
        self.size, self.position = size, pos
        self.rng.bit_generator.state = state["rng"]


class TD3:
    def __init__(self, obs_dim, low, high, settings: TD3Settings, role_conditioned, device="cpu", radius_min=3., radius_max=5., max_noise_fraction=.2, waypoint_projector=None):
        if not 0 < radius_min < radius_max or not 0 < max_noise_fraction <= .2:
            raise ValueError("Invalid annulus or noise fraction")
        self.radius_min, self.radius_max, self.max_noise_fraction = radius_min, radius_max, max_noise_fraction
        self.waypoint_projector = waypoint_projector
        self.device = torch.device(device)
        self.settings, self.obs_dim, self.role_conditioned = settings, obs_dim, role_conditioned
        low, high = np.asarray(low, np.float32), np.asarray(high, np.float32)
        if low.shape != (2,) or high.shape != (2,) or not np.isfinite([low, high]).all() or np.any(high <= low):
            raise ValueError("Waypoint domain must be finite coordinatewise bounds")
        self.low = torch.as_tensor(low, device=self.device)
        self.high = torch.as_tensor(high, device=self.device)
        self.actor = WaypointActor(obs_dim, low, high, settings.hidden_width, role_conditioned, radius_min, radius_max).to(self.device)
        self.critic = TwinCritic(obs_dim, settings.hidden_width, role_conditioned).to(self.device)
        self.actor_target, self.critic_target = deepcopy(self.actor), deepcopy(self.critic)
        self.actor_target.requires_grad_(False)
        self.critic_target.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=settings.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=settings.critic_lr)
        self.updates = 0

    @torch.no_grad()
    def select(self, obs, roles):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        roles = torch.as_tensor(roles, dtype=torch.long, device=self.device)
        return self.actor(obs, roles).cpu().numpy()

    @torch.no_grad()
    def bellman_target(self, batch, noise=None):
        cfg = self.settings
        if noise is None:
            noise = torch.randn_like(batch["actions"]) * cfg.target_noise_m
        # Critical: NEXT role selects the next actor head and both target critics.
        requested = self.actor_target(batch["next_obs"], batch["next_roles"])
        action = bounded_sector_noise(requested, noise, batch["next_obs"], batch["next_roles"],
                                      self.radius_min, self.radius_max, cfg.noise_clip_m,
                                      self.max_noise_fraction)
        if self.waypoint_projector is not None:
            active = batch["terminated"].flatten() < .5
            if bool(active.any()):
                indices = active.nonzero(as_tuple=True)[0]
                safe, feasible = self.waypoint_projector.project(
                    action[indices].cpu().numpy(), batch["next_obs"][indices].cpu().numpy(),
                    batch["next_roles"][indices].cpu().numpy())
                if not bool(feasible.all()):
                    raise RuntimeError("Replay contains a nonterminal state without any safe waypoint")
                action[indices] = torch.as_tensor(safe, device=self.device)
        q1, q2 = self.critic_target(batch["next_obs"], batch["next_roles"], action)
        return batch["rewards"] + cfg.gamma * (1 - batch["terminated"]) * torch.minimum(q1, q2)

    def update(self, replay, batch_size):
        batch = replay.sample(batch_size, self.device)
        target = self.bellman_target(batch)
        q1, q2 = self.critic(batch["obs"], batch["roles"], batch["actions"])
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite high-level critic loss")
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float("inf"), error_if_nonfinite=True)
        self.critic_optimizer.step()
        self.updates += 1
        metrics = dict(critic_loss=loss.item(), q1_mean=q1.mean().item(), q2_mean=q2.mean().item(),
                       target_mean=target.mean().item(), target_abs_max=target.abs().max().item(),
                       td_abs_mean=((q1-target).abs().mean()+(q2-target).abs().mean()).item()/2,
                       critic_grad_norm=grad.item())
        if self.updates % self.settings.policy_delay == 0:
            self.critic.requires_grad_(False)
            try:
                action = self.actor(batch["obs"], batch["roles"])
                if self.waypoint_projector is not None:
                    safe, feasible = self.waypoint_projector.project(
                        action.detach().cpu().numpy(), batch["obs"].cpu().numpy(),
                        batch["roles"].cpu().numpy())
                    if not bool(feasible.all()):
                        raise RuntimeError("Replay contains an acted state without any safe waypoint")
                    # Forward pass uses executed safe actions. The straight-through
                    # gradient is an approximation for the discrete safety search.
                    safe = torch.as_tensor(safe, device=self.device)
                    action = action + (safe-action).detach()
                actor_loss = -self.critic.q1(self.critic.features(batch["obs"], batch["roles"], action)).mean()
                if not torch.isfinite(actor_loss):
                    raise FloatingPointError("Nonfinite high-level actor loss")
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), float("inf"), error_if_nonfinite=True)
                self.actor_optimizer.step()
            finally:
                self.critic.requires_grad_(True)
            metrics.update(actor_loss=actor_loss.item(), actor_grad_norm=actor_grad.item())
            with torch.no_grad():
                for source, target_net in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
                    for p, p_target in zip(source.parameters(), target_net.parameters()):
                        p_target.lerp_(p, self.settings.tau)
        return metrics

    def _action_contract(self):
        if self.waypoint_projector is None:
            return ("parent_sector_annulus_v4", self.radius_min, self.radius_max, self.max_noise_fraction)
        if self.waypoint_projector.safety_mode == "lidar_5m":
            return ("lidar_parent_sector_annulus_v1", self.radius_min, self.radius_max,
                    self.max_noise_fraction, self.waypoint_projector.lidar_block_range_m,
                    self.waypoint_projector.max_turn_rad)
        return ("safe_parent_sector_annulus_v6", self.radius_min, self.radius_max,
                self.max_noise_fraction, self.waypoint_projector.center_clearance_m,
                self.waypoint_projector.max_turn_rad)

    def state_dict(self):
        contract = self._action_contract()
        return dict(settings=asdict(self.settings), obs_dim=self.obs_dim,
                    action_contract=contract,
                    role_conditioned=self.role_conditioned, low=self.low.cpu(), high=self.high.cpu(),
                    updates=self.updates, **{k: getattr(self, k).state_dict() for k in
                    ("actor", "critic", "actor_target", "critic_target", "actor_optimizer", "critic_optimizer")})

    def load_state_dict(self, state):
        contract = self._action_contract()
        if state.get("action_contract") != contract:
            raise ValueError("Parent-sector annulus action contract changed")
        if state["settings"] != asdict(self.settings) or state["obs_dim"] != self.obs_dim or state["role_conditioned"] != self.role_conditioned:
            raise ValueError("High-level TD3 contract mismatch")
        if not torch.equal(state["low"].cpu(), self.low.cpu()) or not torch.equal(state["high"].cpu(), self.high.cpu()):
            raise ValueError("Waypoint domain changed")
        for k in ("actor", "critic", "actor_target", "critic_target", "actor_optimizer", "critic_optimizer"):
            getattr(self, k).load_state_dict(state[k])
        self.updates = state["updates"]
