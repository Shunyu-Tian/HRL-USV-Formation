"""Headless native physics and interleaved C++ lidar with measured-hit evidence."""

import hashlib
import json
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np

import project_paths as paths
from simulation import LakeSession

ENGINE = Path(str(paths.REPO_ROOT / "engine"))


def native_engine_identity():
    manifest_path = paths.RUNTIME_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    binary = paths.SIMULATOR_EXE

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    for artifact in manifest["artifacts"]:
        target = paths.SIMULATOR_ROOT / artifact["path"]
        if digest(target) != artifact["sha256"]:
            raise RuntimeError("Packaged runtime changed: " + str(target))
    return dict(
        binary=str(binary),
        sha256=digest(binary),
        build_id=manifest["build_id"],
        map=str(manifest_path),
        map_sha256=digest(manifest_path),
        manifest=str(manifest_path),
        runtime_kind="packaged_win64_game",
    )


def decode_hit_diagnostics(buffer):
    data = np.asarray(buffer).copy()
    raw, accepted, minimum, sectors = {}, {}, {}, {}
    for i, name in enumerate(("USV_02", "USV_03", "USV_04")):
        row = data[4 + i * 33 : 4 + (i + 1) * 33]
        raw[name] = int(row[0])
        accepted[name] = int(row[1])
        if row[1]:
            minimum[name] = float(row[2])
        for sector, value in enumerate(row[3:]):
            if value < 45:
                sectors.setdefault(str(sector), {})[name] = float(value)
    return dict(
        captured_sequence=int(data[0]),
        scan_s=float(data[1]),
        rays_requested=int(data[2]),
        pattern_version=int(data[3]),
        raw_boat_hits=raw,
        accepted_boat_hits=accepted,
        min_boat_return_m=minimum,
        boat_sector_ranges_m=sectors,
        diagnostic_only=True,
        note="Actor identities come from the same accepted UE ray hits; only N x 5 point clouds enter policy sectors.",
    )


class FastNativeSession(LakeSession):
    @staticmethod
    def training_contract():
        identity = native_engine_identity()
        return dict(
            backend="standalone",
            scanner="native_interleaved_channel_azimuth_v2",
            physics_dt=1 / 60,
            engine_sha256=identity["sha256"],
            map_sha256=identity["map_sha256"],
            buoyancy="full_columns_aggregate_resultant_v1",
            unlimited_clock=True,
        )

    def __init__(self, unlimited_clock=True, aggregate_buoyancy=True, **kwargs):
        kwargs.setdefault("fps_limit", 0)
        kwargs.setdefault("headless", True)
        kwargs.setdefault("window_size", (320, 180))
        super().__init__(**kwargs)
        self.hit_buffer = None
        self.hit_sensor_name = None
        self.hit_cache = None
        self.recent_profiles = deque(maxlen=64)
        self.last_profile = {}
        self.unlimited_clock = bool(unlimited_clock)
        self.aggregate_buoyancy = bool(aggregate_buoyancy)

    def _engine_arguments(self):
        # World physics already fixes each tick to 1/60 s. Benchmark mode also
        # removes application-level wall-clock sleeps (including battery caps).
        clock_args = ["-benchmark", "-fps=60"] if self.unlimited_clock else []
        return clock_args + (["-LakeAggregateBuoyancy"] if self.aggregate_buoyancy else [])

    def _scenario(self):
        scenario = super()._scenario()
        for agent in scenario["agents"]:
            for sensor in agent["sensors"]:
                if sensor["sensor_name"] == "Lidar":
                    sensor["configuration"].update(
                        InterleaveChannelAzimuths=True, ShipHitDiagnostics=True
                    )
        return scenario

    def __enter__(self):
        self.engine_identity = native_engine_identity()
        super().__enter__()
        try:
            self._bind_hit_buffer()
            for _ in range(12):
                self.step({})
                if self.hit_buffer[0] > 0 and self.hit_buffer[3] == 2:
                    break
            else:
                raise RuntimeError(
                    f"Native interleaved scanner/diagnostic buffer unavailable: {self.hit_buffer[:4].tolist()}"
                )
            import os

            import psutil

            own = psutil.Process(self.proc.pid)
            if os.name == "nt":
                own.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            allowed = psutil.Process().cpu_affinity()
            selected = allowed[::2][:6]
            if selected:
                own.cpu_affinity(selected)
            self.backend_metadata = dict(
                self.training_contract(),
                headless=self.headless,
                rendering=not self.headless,
                ue_pid=self.proc.pid,
                process_created=psutil.Process(self.proc.pid).create_time(),
                ue_log=str(self.log_path),
                scan_rays=2400,
                scan_interval_ticks=6,
                decision_hz=10,
                physics_hz=60,
                engine=self.engine_identity,
                sensor_source="native_complex_lidar_channel",
                collision_source="native_collision_sensor",
                hit_attribution="measured_ue_hit_actors_diagnostic_only",
                unlimited_clock=self.unlimited_clock,
                buoyancy="full_columns_aggregate_resultant_v1"
                if self.aggregate_buoyancy
                else "legacy_per_column",
            )
            return self
        except BaseException:
            self.close()
            raise

    def _bind_hit_buffer(self):
        sensor_name = self.env.agents["USV_01"].sensors["Lidar"].name
        if sensor_name != self.hit_sensor_name:
            self.hit_buffer = self.env._client.malloc(
                f"USV_01_{sensor_name}_hit_diagnostics", [103], np.float32
            )
            self.hit_sensor_name = sensor_name
            self.hit_cache = None

    def _normalize_state(self, state):
        state = super()._normalize_state(state)
        if self.hit_buffer is not None:
            self._bind_hit_buffer()
            if (
                self.hit_cache is None
                or int(self.hit_buffer[0]) != self.hit_cache["captured_sequence"]
            ):
                self.hit_cache = decode_hit_diagnostics(self.hit_buffer)
            state["USV_01"]["_lidar_diagnostics"] = self.hit_cache
        return state

    def step(self, actions=None):
        started = perf_counter()
        state = super().step(actions)
        scan = state["USV_01"].get("_lidar_diagnostics", {})
        self.last_profile = dict(
            sequence=self.ticks,
            round_trip_s=perf_counter() - started,
            scan_s=scan.get("scan_s", 0) if state["USV_01"].get("_lidar_captured") else 0,
        )
        self.recent_profiles.append(self.last_profile)
        return state

    def reset(self):
        self.recent_profiles.clear()
        return super().reset()
