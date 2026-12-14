"""Four-USV synchronous HoloOcean backend for FormationLake_Compact.

Only this formation project owns the new controls and spawn placement. The
original navigation environment, its packaged map and the frozen Actor are
left unchanged.
"""

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from lake import config as lake_config
from lake.pid import forward_speed_mps
from traffic.fast_session import FastNativeSession, native_engine_identity

from ..environment import FleetFrame
from ..identity import VESSEL_NAMES, frontmost_vehicle_id
from ..observations import Snapshot
from .compact_geometry import CompactLakeGeometry
from .navigation_memory import NavigationMemory


MODEL_DIR = Path(__file__).resolve().parents[2] / "models/navigation"
NAMES = VESSEL_NAMES
DT = 1 / 60


class CompactFormationSession(FastNativeSession):
    """Keep scenario metadata aligned with the authoritative formation poses."""

    def __init__(self, initial_poses, **kwargs):
        self.initial_poses = np.asarray(initial_poses, dtype=float)
        super().__init__(**kwargs)

    def _scenario(self):
        scenario = super()._scenario()
        if tuple(agent["agent_name"] for agent in scenario["agents"]) != NAMES:
            raise RuntimeError("Compact map scenario must expose all four physical USVs")
        for agent, pose in zip(scenario["agents"], self.initial_poses):
            agent["location"] = [float(pose[0]), float(pose[1]), -lake_config.DRAFT]
            agent["rotation"] = [0.0, 0.0, math.degrees(float(pose[2]))]
        return scenario


class CompactLakeBackend:
    """One physics tick, four PI loops and four complete navigation memories."""

    kind = "holo_ocean_compact_lake_four_usv"

    def __init__(self, config, stage, *, session_factory=CompactFormationSession, geometry=None, render=False, video_path=None):
        if stage != "nonleader":
            raise ValueError("Compact formation training has one frozen leader and three learners")
        self.config = config
        self.apf_leader = config.get("leader_control") == "geodesic_apf_to_mission_goal"
        self.poses = np.asarray(config["mission"]["initial_poses"], dtype=float)
        if self.poses.shape != (4, 3) or not np.isfinite(self.poses).all():
            raise ValueError("Exactly four finite initial poses are required")
        if frontmost_vehicle_id(self.poses) != 1:
            raise ValueError("USV_01 must be physically foremost before native training")
        self.geometry = geometry or CompactLakeGeometry()
        self.nav_environment = {}
        self.rate_scale = 1.0
        self.session_factory = session_factory
        self.render = bool(render)
        self.video_path = Path(video_path).resolve() if video_path else None
        if self.video_path and not self.render:
            raise ValueError("Native 3D video capture requires rendering")
        self.video_process = None
        self.video_log = None
        self.lake = None
        self.tick = 0
        self.ready = False
        self.closed = False
        engine = native_engine_identity()
        self.identity = dict(
            kind=self.kind,
            map=lake_config.MAP,
            runtime_build_id=engine["build_id"],
            runtime_sha256=engine["sha256"],
            runtime_manifest_sha256=engine["map_sha256"],
            geometry_sha256=self.geometry.sha256,
            basin_radius_m=None,
            virtual_geofence=False,
            static_distance_scope="exported_obstacle_polygons_only; native contacts also terminate",
            initial_poses=self.poses.tolist(),
            sensor_mode=("map_and_boat_position_leader_native_lidar_followers" if self.apf_leader
                         else "native_interleaved_four_lidar"),
            physics_dt_s=DT,
        )

    def _open(self):
        if self.lake is None:
            session_options = dict(
                waves=float(self.config["mission"]["waves"]),
                lidar=True,
                camera=self.video_path is not None,
                single_boat=False,
                traffic_boats=(),
                headless=not self.render,
            )
            if self.render:
                session_options.update(window_size=(1280, 720), fps_limit=60, unlimited_clock=False)
            self.lake = self.session_factory(self.poses, **session_options).__enter__()
        else:
            self.lake.reset()
        if tuple(self.lake.env.agents) != NAMES:
            raise RuntimeError("Native map did not load USV_01 through USV_04")

    def reset(self, seed):
        if self.closed:
            raise RuntimeError("Backend is closed")
        self.ready = False
        self._open()
        # Existing map actors ignore scenario spawn coordinates. Teleport all
        # four together after each native reset, then clear momentum in place.
        for name, pose in zip(NAMES, self.poses):
            self.lake.env.agents[name].teleport(
                [float(pose[0]), float(pose[1]), -lake_config.DRAFT],
                [0.0, 0.0, math.degrees(float(pose[2]))],
            )
        state = self.lake.step({})
        for name, pose in zip(NAMES, self.poses):
            self.lake.env.agents[name].set_physics_state(
                [float(pose[0]), float(pose[1]), -lake_config.DRAFT],
                [0.0, 0.0, math.degrees(float(pose[2]))],
                [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            )
        state = self.lake.step({})
        for name, pose in zip(NAMES, self.poses):
            actual = np.asarray(state[name]["Dynamics"])[6:8]
            if np.linalg.norm(actual - pose[:2]) > 0.05:
                raise RuntimeError(f"{name} failed to reach its configured 3 m formation start")
        self.memories = [NavigationMemory(self.nav_environment, pose[:2], pose[2]) for pose in self.poses]
        # GPS and native LiDAR have 10 Hz cadence. Warm them without thrust;
        # no upper-layer time elapses until all four memories are ready.
        for _ in range(12):
            state = self.lake.step({})
            for name, memory in zip(NAMES, self.memories):
                memory.receive_native(state[name])
            if all(memory.scan_history.samples and memory.gps_received
                   for memory in self.memories):
                break
        if not all(memory.scan_history.samples and memory.gps_received for memory in self.memories):
            raise RuntimeError("Missing native GPS or LiDAR capture from one or more USVs")
        for pose, memory in zip(self.poses, self.memories):
            if np.linalg.norm(memory.gps_xy - pose[:2]) > 0.5:
                raise RuntimeError("GPS sample is stale or disagrees with a formation spawn")
            memory.start_xy = memory.gps_xy.copy()
        self.tick = 0
        self.ready = True
        if self.video_path:
            self._start_video()
            self._write_video_frame()
        return self._frame(state)

    def _start_video(self):
        encoder = os.environ.get("FORMATION_FFMPEG_EXE")
        if not encoder or not Path(encoder).is_file():
            raise RuntimeError("Set FORMATION_FFMPEG_EXE to a local FFmpeg executable for 3D recording")
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        self.video_log = self.video_path.with_suffix(".ffmpeg.log").open("w", encoding="utf-8")
        self.video_process = subprocess.Popen([
            encoder, "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1280x720",
            "-framerate", "10", "-i", "pipe:0", "-c:v", "libx264",
            "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p",
            str(self.video_path),
        ], stdin=subprocess.PIPE, stderr=self.video_log)

    def _write_video_frame(self):
        if self.video_process is None:
            return
        cameras = [self.lake.env.agents[name].sensors["Camera"]._sensor_data_buffer
                   for name in NAMES]
        if any(frame.shape != (360, 640, 4) for frame in cameras):
            raise RuntimeError("Unexpected native 3D camera frame size")
        top = np.concatenate((cameras[0][:, :, :3], cameras[1][:, :, :3]), axis=1)
        bottom = np.concatenate((cameras[2][:, :, :3], cameras[3][:, :, :3]), axis=1)
        mosaic = np.concatenate((top, bottom), axis=0).copy()
        self.video_process.stdin.write(mosaic.tobytes())

    def _frame(self, state):
        dynamics = np.stack([np.asarray(state[name]["Dynamics"], dtype=float).copy() for name in NAMES])
        positions = dynamics[:, 6:8].copy()
        heading = np.deg2rad(dynamics[:, 17])
        surge = np.array([forward_speed_mps(d) for d in dynamics])
        sway = -np.sin(heading) * dynamics[:, 3] + np.cos(heading) * dynamics[:, 4]
        velocity = np.column_stack((surge, sway, dynamics[:, 14]))
        scan = np.stack([memory.scan_m.copy() for memory in self.memories])
        snapshot = Snapshot(positions, heading, velocity, scan)
        observations = np.stack([memory.observation(d, self.rate_scale)
                                 for memory, d in zip(self.memories, dynamics)])
        gps = np.stack([memory.gps_xy.copy() for memory in self.memories])
        estimated_yaw = np.array([memory.yaw_est_rad for memory in self.memories])
        contacts = np.array([bool(np.any(state[name]["Collision"])) for name in NAMES])
        return FleetFrame(snapshot, observations, gps, estimated_yaw,
                          self.geometry.center_distances(positions), contacts, self.tick * DT)

    def step(self, velocity_references):
        raise NotImplementedError("Use paper_runtime.navigation40.install PDBackend")

    def close(self):
        video_error = None
        if self.video_process is not None:
            self.video_process.stdin.close()
            exit_code = self.video_process.wait(timeout=60)
            self.video_process = None
            self.video_log.close()
            self.video_log = None
            if exit_code:
                video_error = RuntimeError(f"3D video encoder failed; see {self.video_path.with_suffix('.ffmpeg.log')}")
        if self.lake is not None:
            self.lake.close()
            self.lake = None
        self.closed = True
        self.ready = False
        if video_error:
            raise video_error


def make_backend(config, stage):
    return CompactLakeBackend(config, stage)


def make_rendered_backend(config, stage):
    """Use the same native physics with the packaged game's 3D window visible."""
    return CompactLakeBackend(config, stage, render=True,
                              video_path=os.environ.get("FORMATION_VIDEO_PATH"))
