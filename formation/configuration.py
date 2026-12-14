"""No guessed scientific hyperparameters: remaining unknown values use JSON null."""

import json
from pathlib import Path

import numpy as np

from .rewards import RewardSettings
from .td3 import TD3Settings
from .identity import LEADER_ID, VESSEL_NAMES, frontmost_vehicle_id


PARAMETERS = {
    "mission.goal_xy": ("共同任务目标中心，惯性/客户端坐标", "m", "finite_pair"),
    "mission.goal_radius_m": ("四艇共同目标区域半径 R_g", "m", "positive"),
    "mission.nominal_spacing_m": ("父子边名义间距 d*", "m", "positive"),
    "mission.hull_radius_m": ("艇体包络圆半径 R_b", "m", "positive"),
    "mission.clearance_m": ("包络圆之间及与静态障碍的要求净距 δ", "m", "positive"),
    "mission.initial_poses": ("四艇初始位姿，物理ID顺序；每项[x,y,yaw_rad]", "m,rad", "poses"),
    "mission.waves": ("固定波浪强度；0至2", "ratio", "waves"),
    "control.upper_period_s": ("上层目标点保持/AHC重建周期 Δt", "s", "positive"),
    "control.max_upper_steps": ("每回合采样时限；只标记 truncated", "cycles", "integer"),
    "waypoint.low_xy": ("相对目标点XY包围盒下界（另有环形半径约束）", "m", "finite_pair"),
    "waypoint.high_xy": ("相对目标点XY包围盒上界（另有环形半径约束）", "m", "finite_pair"),
    "waypoint.radius_min_m": ("相对目标点最小半径", "m", "positive"),
    "waypoint.radius_max_m": ("相对目标点最大半径", "m", "positive"),
    "waypoint.max_noise_fraction": ("扰动向量范数/原输出向量范数上限", "ratio", "unit_interval"),
    "reward.formation_weight": ("w_f，队形质量改善的主要奖励权重", "weight", "positive"),
    "reward.formation_tolerance_m": ("父子距离误差的正奖励容许范围", "m", "positive"),
    "reward.safety_weight": ("w_s，不足净距惩罚", "weight", "positive"),
    "reward.collision_weight": ("w_c，碰撞惩罚", "weight", "positive"),
    "reward.step_weight": ("w_t，每上层步时间成本", "weight", "positive"),
    "reward.success_weight": ("w_g，全队无碰撞到达奖励", "weight", "positive"),
}

for stage, title in (("nonleader", "共享非领航者训练"),):
    for key, description, unit, rule in (
        ("gamma", "折扣因子", "ratio", "unit_interval"),
        ("tau", "软更新系数", "ratio", "unit_interval"),
        ("actor_lr", "Actor学习率", "rate", "positive"),
        ("critic_lr", "Critic学习率", "rate", "positive"),
        ("policy_delay", "Actor及两个目标网络延迟", "updates", "delay"),
        ("target_noise_m", "目标策略平滑噪声标准差（两维相同）", "m", "positive"),
        ("noise_clip_m", "目标平滑噪声裁剪绝对值", "m", "positive"),
        ("hidden_width", "共享编码器/MLP宽度（两层，头为线性层）", "units", "integer"),
    ):
        PARAMETERS[f"{stage}.td3.{key}"] = (title + "：" + description, unit, rule)
    for key, description, unit, rule in (
        ("episodes", "回合数", "episodes", "integer"),
        ("batch_size", "批量大小", "transitions", "integer"),
        ("replay_capacity", "回放容量", "transitions", "integer"),
        ("learning_starts", "开始更新所需回放条数", "transitions", "integer"),
        ("warmup_steps", "均匀随机目标点探索步数", "upper cycles", "nonnegative_integer"),
        ("updates_per_step", "每个上层全队周期的梯度更新次数", "updates", "integer"),
        ("exploration_std_m", "行为探索高斯噪声标准差（两维相同）", "m", "positive"),
        ("seed", "随机种子", "integer", "nonnegative_integer"),
        ("checkpoint_every", "完整检查点保存回合间隔", "episodes", "integer"),
    ):
        PARAMETERS[f"{stage}.training.{key}"] = (title + "：" + description, unit, rule)


FIXED = {
    "schema": "formation_framework_v7",
    "team_size": 4,
    "leader_id": LEADER_ID,
    "vehicle_ids": list(VESSEL_NAMES),
    "lidar_sectors": 30,
    "navigation_observation_size": 40,
    "navigation_period_s": 0.1,
    "physics_dt_s": 1 / 60,
    "communication": "synchronous_full_position_broadcast",
    "action_representation": "relative_inertial_parent_sector_annulus_xy_m",
    "waypoint_sector_rule": "deputy_leader_semicircle_followers_parent_intersection",
    "reward_scale": 1.0,
    "leader_control": "frozen_navigation_to_mission_goal",

}


def get(config, path):
    value = config
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def template():
    result = dict(FIXED)
    for path in PARAMETERS:
        node = result
        parts = path.split(".")
        for key in parts[:-1]:
            node = node.setdefault(key, {})
        node[parts[-1]] = None
    result["reward"]["progress_weight"] = 0.0
    return result


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def unresolved(config):
    return [path for path in PARAMETERS if get(config, path) is None]


def validate(config):
    if config.get("reward", {}).get("progress_weight") != 0:
        raise ValueError("Frozen leader has no progress training reward; progress_weight must be zero")
    if "leader" in config:
        raise ValueError("Leader TD3 configuration is obsolete")
    missing = unresolved(config)
    if missing:
        raise ValueError("待确定参数，不允许用隐含默认值开始训练：\n" + "\n".join(missing))
    for name, value in FIXED.items():
        if name == "leader_control" and config.get(name) in (
                "frozen_navigation_to_mission_goal", "geodesic_apf_to_mission_goal"):
            continue
        if config.get(name) != value:
            raise ValueError(f"Fixed framework contract changed: {name}")
    for path, (_, _, rule) in PARAMETERS.items():
        v = get(config, path)
        valid = False
        if rule in ("integer", "nonnegative_integer", "delay"):
            valid = type(v) is int and v >= {"integer": 1, "nonnegative_integer": 0, "delay": 2}[rule]
        elif rule == "finite_pair":
            valid = np.shape(v) == (2,) and np.isfinite(v).all()
        elif rule == "poses":
            valid = np.shape(v) == (4, 3) and np.isfinite(v).all()
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
            valid = (v > 0 if rule == "positive" else 0 < v < 1 if rule == "unit_interval" else 0 <= v <= 2)
        if not valid:
            raise ValueError(f"Invalid parameter: {path} ({rule})")
    if np.any(np.asarray(config["waypoint"]["high_xy"]) <= config["waypoint"]["low_xy"]):
        raise ValueError("Waypoint upper bounds must exceed lower bounds")
    w = config["waypoint"]
    if w.get("safety_mode", "map") not in ("map", "lidar_5m"):
        raise ValueError("Unknown waypoint safety mode")
    if w.get("safety_mode") == "lidar_5m" and (not isinstance(w.get("lidar_block_range_m"), (int, float))
            or isinstance(w["lidar_block_range_m"], bool) or not np.isfinite(w["lidar_block_range_m"])
            or w["lidar_block_range_m"] <= 0):
        raise ValueError("LiDAR waypoint blocking range must be positive")
    if not 0 < w["radius_min_m"] < w["radius_max_m"] or w["max_noise_fraction"] > .2:
        raise ValueError("Invalid annular radius or noise fraction > 20%")
    if w["low_xy"] != [-w["radius_max_m"]]*2 or w["high_xy"] != [w["radius_max_m"]]*2:
        raise ValueError("XY bounds must enclose the relative annulus exactly")
    constrained = "max_turn_deg" in w or "static_clearance_m" in w
    if "turn_fallback" in w and w["turn_fallback"] != "minimum_safe_parent_turn":
        raise ValueError("Unknown constrained waypoint turn fallback")
    if "turn_fallback" in w and not constrained:
        raise ValueError("Turn fallback requires constrained waypoints")
    if constrained:
        angle, clearance = w.get("max_turn_deg"), w.get("static_clearance_m")
        if (not isinstance(angle, (int, float)) or isinstance(angle, bool) or not np.isfinite(angle)
                or not 0 < angle <= 30):
            raise ValueError("Constrained waypoint turn must be in (0,30] degrees")
        if (not isinstance(clearance, (int, float)) or isinstance(clearance, bool)
                or not np.isfinite(clearance) or clearance <= 0):
            raise ValueError("Static obstacle clearance must be positive")
    cap = config["control"].get("leader_speed_cap_mps")
    if cap is not None and (not isinstance(cap, (int, float)) or isinstance(cap, bool)
                            or not np.isfinite(cap) or not 0 < cap <= 1):
        raise ValueError("Leader speed cap must be in (0,1] m/s")
    ratio = config["control"]["upper_period_s"] / config["navigation_period_s"]
    if ratio < 1 or not np.isclose(ratio, round(ratio)):
        raise ValueError("Upper period must be an integer multiple of the frozen 0.1s navigation period")
    mission = config["mission"]
    if mission["nominal_spacing_m"] <= 2*mission["hull_radius_m"] + mission["clearance_m"]:
        raise ValueError("Nominal spacing must exceed the configured safe disk separation")
    positions = np.asarray(mission["initial_poses"],dtype=float)[:,:2]
    if frontmost_vehicle_id(mission["initial_poses"]) != LEADER_ID:
        raise ValueError("USV_01 must be the unique foremost boat at the initial heading")
    heading = np.asarray(mission["initial_poses"], dtype=float)[0, 2]
    forward = np.array([np.cos(heading), np.sin(heading)])
    if np.dot(np.asarray(mission["goal_xy"]) - positions[0], forward) <= 0:
        raise ValueError("Initial leader heading must face the mission-goal half-plane")
    pair = np.linalg.norm(positions[:,None]-positions[None,:],axis=-1)
    pair[np.diag_indices(4)] = np.inf
    if pair.min() < 2*mission["hull_radius_m"] + mission["clearance_m"]:
        raise ValueError("Initial boats violate configured safe separation")
    if mission["nominal_spacing_m"] - config["reward"]["formation_tolerance_m"] <= 2*mission["hull_radius_m"] + mission["clearance_m"]:
        raise ValueError("Positive formation band must not overlap configured unsafe separation")
    for stage in ("nonleader",):
        t = config[stage]["training"]
        if not t["batch_size"] <= t["learning_starts"] <= t["replay_capacity"]:
            raise ValueError(f"{stage}: require batch_size <= learning_starts <= replay_capacity")
        TD3Settings(**config[stage]["td3"])
    reward_settings(config)
    return config


def reward_settings(config):
    m = config["mission"]
    return RewardSettings(m["nominal_spacing_m"], m["hull_radius_m"], m["clearance_m"], m["goal_radius_m"],
                          **config["reward"])
