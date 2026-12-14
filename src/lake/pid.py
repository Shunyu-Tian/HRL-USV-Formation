"""Reusable heading, forward-speed and yaw-rate PI control for CompactUSV."""

import math
from dataclasses import dataclass

from lake import config as c

DT = 1.0 / 60.0


def clamp(value, low, high):
    return max(low, min(high, value))


def angle_error_deg(target, measured):
    return (target - measured + 180.0) % 360.0 - 180.0


def forward_speed_mps(dynamics):
    yaw = math.radians(float(dynamics[17]))
    return float(dynamics[3]) * math.cos(yaw) + float(dynamics[4]) * math.sin(yaw)


@dataclass(frozen=True)
class ControlSample:
    left_n: float
    right_n: float
    speed_mps: float
    yaw_deg: float
    heading_error_deg: float
    yaw_rate_deg_s: float
    target_yaw_rate_deg_s: float


class HeadingHoldController:
    """航向外环、偏航角速度 PI、前向速度 PI；使用 HoloOcean 客户端坐标。"""

    def __init__(self, heading_deg, speed_mps, yaw_rate_deg_s=None):
        if (heading_deg is None) == (yaw_rate_deg_s is None):
            raise ValueError("必须且只能指定目标航向或目标偏航角速度")
        if heading_deg is not None and not math.isfinite(heading_deg):
            raise ValueError("目标航向必须是有限角度")
        if yaw_rate_deg_s is not None and (
            not math.isfinite(yaw_rate_deg_s) or abs(yaw_rate_deg_s) > 30
        ):
            raise ValueError("目标偏航角速度必须在 -30～30 °/s")
        if not math.isfinite(speed_mps) or not 0 <= speed_mps <= 1.0:
            raise ValueError("目标速度必须在 0～1.0 m/s")
        self.heading_deg = heading_deg
        self.yaw_rate_deg_s = yaw_rate_deg_s
        self.speed_mps = speed_mps
        self.speed_integral = 0.0
        self.yaw_rate_integral = 0.0
        self.speed_reference = 0.0
        self.yaw_rate_reference = 0.0
        self.emergency_speed_cap = None

    def set_velocity_target(self, speed_mps, yaw_rate_deg_s):
        """Update the direct speed/rate setpoint without resetting PI state."""
        if self.heading_deg is not None:
            raise ValueError("动态速度目标仅适用于角速度控制模式")
        if not math.isfinite(speed_mps) or not 0 <= speed_mps <= 1.0:
            raise ValueError("目标速度必须在 0～1.0 m/s")
        if not math.isfinite(yaw_rate_deg_s) or abs(yaw_rate_deg_s) > 30:
            raise ValueError("目标偏航角速度必须在 -30～30 °/s")
        self.speed_mps = speed_mps
        self.yaw_rate_deg_s = yaw_rate_deg_s

    def update(self, dynamics, dt=DT):
        if len(dynamics) != 18 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("需要 18 维 Dynamics 数据和正的时间步长")
        vx, vy = float(dynamics[3]), float(dynamics[4])
        yaw_rate, yaw_deg = float(dynamics[14]), float(dynamics[17])
        if not all(map(math.isfinite, (vx, vy, yaw_rate, yaw_deg))):
            raise ValueError("Dynamics 中存在非有限运动状态")

        forward_speed = forward_speed_mps(dynamics)
        error_deg = (
            angle_error_deg(self.heading_deg, yaw_deg) if self.heading_deg is not None else 0.0
        )
        raw_rate = (
            clamp(1.5 * math.radians(error_deg), -0.45, 0.45)
            if self.heading_deg is not None
            else math.radians(self.yaw_rate_deg_s)
        )
        self.yaw_rate_reference += clamp(raw_rate - self.yaw_rate_reference, -0.7 * dt, 0.7 * dt)
        target_rate = self.yaw_rate_reference
        rate_error = target_rate - yaw_rate
        # 差动量为两推进器半推力差；0.49 m 是 2 × 0.245 m 的有效力臂。
        rate_feedforward = (2.0 * target_rate + 2.0 * target_rate * abs(target_rate)) / 0.49
        candidate_rate = clamp(self.yaw_rate_integral + rate_error * dt, -0.5, 0.5)
        requested_rate = rate_feedforward + 4.0 * rate_error + 1.2 * candidate_rate
        if (requested_rate > 6 and rate_error > 0) or (requested_rate < -6 and rate_error < 0):
            candidate_rate = self.yaw_rate_integral
            requested_rate = rate_feedforward + 4.0 * rate_error + 1.2 * candidate_rate
        self.yaw_rate_integral = candidate_rate
        differential = clamp(requested_rate, -6.0, 6.0)
        self.speed_reference += clamp(self.speed_mps - self.speed_reference, -0.5 * dt, 0.5 * dt)
        if self.emergency_speed_cap is not None:
            self.speed_reference = min(self.speed_reference, self.emergency_speed_cap)
            # Do not let an accumulated positive integral sustain thrust
            # when a safety guard demands immediate deceleration.
            self.speed_integral = min(self.speed_integral, 0.0)
        speed_error = self.speed_reference - forward_speed
        # 与当前 CompactUSV.cpp 的前向阻力 5u + 10u|u| 对应，作为初始整定前馈。
        feedforward = 0.5 * (
            5.0 * self.speed_reference + 10.0 * self.speed_reference * abs(self.speed_reference)
        )
        lower = -c.THRUST_REVERSE + abs(differential)
        upper = c.THRUST_FORWARD - abs(differential)
        # 起航时的大误差由比例项处理；接近目标后才积分，避免启动阶段积累偏置。
        can_integrate = (
            abs(self.speed_reference - self.speed_mps) <= 0.02 and abs(speed_error) <= 0.1
        ) or speed_error * self.speed_integral < 0
        candidate = (
            clamp(self.speed_integral + speed_error * dt, -2.0, 2.0)
            if can_integrate
            else self.speed_integral
        )
        requested = feedforward + 8.0 * speed_error + 2.0 * candidate
        if (requested > upper and speed_error > 0) or (requested < lower and speed_error < 0):
            candidate = self.speed_integral
            requested = feedforward + 8.0 * speed_error + 2.0 * candidate
        self.speed_integral = candidate
        common = clamp(requested, lower, upper)
        return ControlSample(
            left_n=common - differential,
            right_n=common + differential,
            speed_mps=forward_speed,
            yaw_deg=yaw_deg,
            heading_error_deg=error_deg,
            yaw_rate_deg_s=math.degrees(yaw_rate),
            target_yaw_rate_deg_s=math.degrees(target_rate),
        )
