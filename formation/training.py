"""Train three nonleaders; the leader navigates directly to the mission goal."""

import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .configuration import reward_settings, validate
from .environment import FormationEnvironment
from .td3 import ReplayBuffer, TD3, TD3Settings
from .waypoints import sample_parent_sector, bounded_sector_noise
from .safe_waypoints import SafeWaypointProjector
from .leader_apf import LeaderAPF


class StageTrainer:
    """Four boats, frozen navigation, and one shared nonleader TD3.

    Checkpoints are taken at episode boundaries only. Backend physics is RESET
    on the next episode, not claimed to be bitwise resumed mid-physics-step.
    """

    def __init__(self, config, stage, navigation, backend, device="cpu", leader_state=None):
        validate(config)
        if stage != "nonleader" or leader_state is not None:
            raise ValueError("Only nonleader training is supported; no leader checkpoint is used")
        self.config, self.stage, self.navigation = config, stage, navigation
        self.backend_identity = deepcopy(getattr(backend,"identity",{
            "kind":type(backend).__module__+":"+type(backend).__name__,
            "warning":"No detailed backend identity supplied; suitable only for framework tests",
        }))
        self.training = config[stage]["training"]
        self.rng = np.random.default_rng(self.training["seed"])
        torch.manual_seed(self.training["seed"])
        self.low, self.high = np.asarray(config["waypoint"]["low_xy"]), np.asarray(config["waypoint"]["high_xy"])
        self.waypoint = config["waypoint"]
        self.projector = None
        if "max_turn_deg" in self.waypoint:
            geometry = getattr(backend, "geometry", None) or getattr(backend, "world", None)
            if geometry is None:
                raise TypeError("Constrained training backend must expose static geometry")
            self.projector = SafeWaypointProjector(
                geometry, self.waypoint["radius_min_m"], self.waypoint["radius_max_m"],
                config["mission"]["hull_radius_m"]+self.waypoint["static_clearance_m"],
                self.waypoint["max_turn_deg"],
                self.waypoint.get("turn_fallback") == "minimum_safe_parent_turn",
                self.waypoint.get("safety_mode", "map"), self.waypoint.get("lidar_block_range_m", 5.0))
        self.agent = TD3(45 if self.projector else 42, self.low, self.high,
                         TD3Settings(**config[stage]["td3"]), True, device,
                         self.waypoint["radius_min_m"], self.waypoint["radius_max_m"],
                         self.waypoint["max_noise_fraction"], self.projector)
        self.replay = ReplayBuffer(self.training["replay_capacity"], self.agent.obs_dim, self.training["seed"])
        leader_controller = None
        if config["leader_control"] == "geodesic_apf_to_mission_goal":
            geometry = getattr(backend, "geometry", None)
            if geometry is None:
                raise TypeError("APF leader requires a backend with static map geometry")
            leader_controller = LeaderAPF(geometry, config["mission"]["goal_xy"],
                config["mission"]["goal_radius_m"], config["control"]["leader_speed_cap_mps"],
                config["mission"]["hull_radius_m"])
            if not leader_controller.reachable(config["mission"]["initial_poses"][0][:2]):
                raise ValueError("APF leader start is not connected to the mission goal")
        self.env = FormationEnvironment(backend, navigation, 4, config["lidar_sectors"],
                    config["mission"]["goal_xy"], reward_settings(config), config["control"]["upper_period_s"],
                    config["physics_dt_s"], config["navigation_period_s"], config["control"]["max_upper_steps"], self.low, self.high, self.waypoint["radius_min_m"], self.waypoint["radius_max_m"],
                    self.projector, config["control"].get("leader_speed_cap_mps"), leader_controller)
        self.steps = self.episodes = 0

    def act(self, state, explore=True):
        obs, roles = state.nonleaders, state.roles
        if explore and self.steps < self.training["warmup_steps"]:
            actions = sample_parent_sector(self.rng, obs, roles,
                                           self.waypoint["radius_min_m"], self.waypoint["radius_max_m"])
        else:
            actions = self.agent.select(obs, roles)
            if explore:
                noise = self.rng.normal(0, self.training["exploration_std_m"], actions.shape).astype(np.float32)
                actions = bounded_sector_noise(torch.from_numpy(actions), torch.from_numpy(noise),
                          torch.from_numpy(obs), torch.from_numpy(roles),
                          self.waypoint["radius_min_m"], self.waypoint["radius_max_m"],
                          self.agent.settings.noise_clip_m, self.waypoint["max_noise_fraction"]).numpy()
        if self.projector is not None:
            proposed = actions.copy()
            actions, feasible, projection = self.projector.project(actions, obs, roles, return_details=True)
            if not bool(feasible.all()):
                raise RuntimeError("No waypoint satisfies distance ring, parent sector, selected obstacle screen and applicable turn limit")
            self.last_safety_correction_m = np.linalg.norm(actions-proposed, axis=1).tolist()
            self.last_turn_deg = projection["turn_deg"]
            self.last_turn_relaxation_deg = projection["relaxation_deg"]
        else:
            self.last_safety_correction_m = [0.0]*3
            self.last_turn_deg = [0.0]*3
            self.last_turn_relaxation_deg = [0.0]*3
        # Offset is anchored once at the upper boundary; absolute goal stays fixed.
        # Keep world-frame goals in float64: rounding a 3 m offset after adding
        # a distant origin can move it across a narrow sector/safety boundary.
        actions = actions.astype(np.float64) + self.env.frame.snapshot.positions[1:]
        leader_waypoint = np.asarray(self.config["mission"]["goal_xy"], dtype=np.float64)[None]
        actions = np.concatenate((leader_waypoint, actions), axis=0)
        return actions

    def remember(self, before, actions, after, info):
        for i in range(3):
            self.replay.add(before.nonleaders[i], int(before.roles[i]), info["relative_actions"][i], info["reward"][i+1],
                            after.nonleaders[i], int(after.roles[i]), info["terminated"])

    def run_episode(self, train=True, seed=None, decision_callback=None):
        if seed is None:
            seed = self.training["seed"] + self.episodes
        state = self.env.reset(seed)
        episode_return = np.zeros(4)
        elapsed = formation_integral = 0.0
        relaxed_waypoint_count = 0
        max_turn_relaxation_deg = 0.0
        metrics = {}
        while True:
            actions = self.act(state, explore=train)
            relaxed_waypoint_count += sum(value > 1e-6 for value in self.last_turn_relaxation_deg)
            max_turn_relaxation_deg = max(max_turn_relaxation_deg, *self.last_turn_relaxation_deg)
            next_state, info = self.env.step(actions)
            if self.projector is not None and not (info["terminated"] or info["truncated"]):
                next_raw = self.agent.select(next_state.nonleaders, next_state.roles)
                _, feasible = self.projector.project(next_raw, next_state.nonleaders, next_state.roles)
                if not bool(feasible.all()):
                    penalty = np.r_[0.0, -self.config["reward"]["collision_weight"]*(~feasible)]
                    info["reward"] += penalty.astype(np.float32)
                    info["terms"]["infeasible_waypoint"] = penalty
                    info["infeasible_waypoint"] = (~feasible).tolist()
                    info["terminated"] = True
                    self.env.done = True
            if train:
                self.remember(state, info["waypoints"], next_state, info)
                self.steps += 1
                if self.replay.size >= self.training["learning_starts"]:
                    for _ in range(self.training["updates_per_step"]):
                        metrics = self.agent.update(self.replay, self.training["batch_size"])
            episode_return += info["reward"]
            elapsed += info["duration_s"]
            # This is a sampled transition-end cost statistic, not the paper's
            # continuous-time J_f integral; label it accordingly in logs.
            formation_integral += float(np.mean(info["formation_cost"][1:])) * info["duration_s"] if len(episode_return)>1 else 0
            if decision_callback:
                decision_callback(dict(step=self.steps, step_in_episode=self.env.steps,
                                       episode=self.episodes+1, roles=state.topology.roles,
                                       next_roles=next_state.topology.roles, parents=info["old_parents"],
                                       next_parents=info["next_parents"], positions=info["next_positions"].tolist(),
                                       waypoints=info["waypoints"].tolist(), relative_actions=info["relative_actions"].tolist(), rewards=info["reward"].tolist(),
                                       step_reward_nonleaders_total=float(np.sum(info["reward"][1:])),
                                       waypoint_safety_correction_m=self.last_safety_correction_m,
                                       waypoint_turn_deg=self.last_turn_deg,
                                       waypoint_turn_relaxation_deg=self.last_turn_relaxation_deg,
                                       angle_limit_applied=(state.nonleaders[:, -7] > .5).tolist() if self.projector else [False]*3,
                                       leader_speed_reference_max=info["leader_speed_reference_max"],
                                       infeasible_waypoint=info.get("infeasible_waypoint", [False]*3),
                                       clearance=info["clearance"].tolist(),
                                       formation_reward=info["terms"]["formation"].tolist(),
                                       formation_hold_bonus=info["formation_hold_bonus"].tolist(),
                                       formation_quality=info["formation_quality_after"].tolist(),
                                       success=bool(info["success"]), terminated=info["terminated"], truncated=info["truncated"],
                                       physics_ticks=info["physics_ticks"], duration_s=info["duration_s"], **metrics))
            state = next_state
            if info["terminated"] or info["truncated"]:
                break
        if train:
            self.episodes += 1
        return dict(episode=self.episodes, steps=self.steps, return_=episode_return.tolist(),
                    episode_reward_nonleaders_total=float(np.sum(episode_return[1:])),
                    relaxed_waypoint_count=relaxed_waypoint_count,
                    max_turn_relaxation_deg=max_turn_relaxation_deg,
                    infeasible_waypoint=bool(info.get("infeasible_waypoint")),
                    success=info["success"], collision=bool(info["collision"].any()), truncated=info["truncated"],
                    simulated_seconds=elapsed, mean_endpoint_normalized_formation_cost=formation_integral/elapsed,
                    replay_size=self.replay.size, updates=self.agent.updates, **metrics)

    def state_dict(self):
        if not self.env.done:
            raise RuntimeError("Save only at an episode boundary")
        return dict(format="upper_formation_checkpoint_v9" if self.projector else "upper_formation_checkpoint_v7", stage=self.stage, config=deepcopy(self.config),
                    navigation=deepcopy(self.navigation.identity), backend=deepcopy(self.backend_identity),
                    agent=self.agent.state_dict(), replay=self.replay.state_dict(),
                    steps=self.steps, episodes=self.episodes, rng=self.rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

    def restore(self, state):
        expected_format = "upper_formation_checkpoint_v9" if self.projector else "upper_formation_checkpoint_v7"
        if state["format"] != expected_format or state["stage"] != self.stage or state["config"] != self.config or state["navigation"] != self.navigation.identity:
            raise ValueError("Checkpoint stage, configuration or navigation model mismatch")
        if state.get("backend") != self.backend_identity:
            raise ValueError("Checkpoint physics backend identity mismatch")
        self.agent.load_state_dict(state["agent"])
        self.replay.load_state_dict(state["replay"])
        self.steps, self.episodes = state["steps"], state["episodes"]
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if state.get("cuda_rng") is not None:
            if not torch.cuda.is_available():
                raise ValueError("CUDA checkpoint requires a CUDA runtime for exact RNG restoration")
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.state_dict(), temporary)
        temporary.replace(path)

    def run(self, output, stop_after=None):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        target = self.training["episodes"] if stop_after is None else min(stop_after, self.training["episodes"])
        try:
            with (output/"episodes.jsonl").open("a", encoding="utf-8") as episodes, (output/"decisions.jsonl").open("a", encoding="utf-8") as decisions:
                def log_decision(row):
                    decisions.write(json.dumps(row, allow_nan=False) + "\n")
                    decisions.flush()
                while self.episodes < target:
                    row = self.run_episode(decision_callback=log_decision)
                    episodes.write(json.dumps(row, allow_nan=False) + "\n")
                    episodes.flush()
                    (output/"status_latest.json").write_text(json.dumps(row,allow_nan=False,indent=2),encoding="utf-8")
                    if self.episodes % self.training["checkpoint_every"] == 0:
                        numbered = output / f"checkpoint_ep_{self.episodes:04d}.pt"
                        self.save(numbered)
                        latest_tmp = output / "checkpoint_latest.tmp.pt"
                        shutil.copyfile(numbered, latest_tmp)
                        latest_tmp.replace(output / "checkpoint.pt")
                    elif (output/"STOP_REQUESTED").exists():
                        self.save(output/"checkpoint.pt")
                    if (output/"STOP_REQUESTED").exists():
                        return
                if self.episodes % self.training["checkpoint_every"]:
                    self.save(output/"checkpoint.pt")
        finally:
            self.env.close()
