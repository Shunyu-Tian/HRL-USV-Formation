"""启动紧凑湖与四艘 1.2 米船。默认零推力，保持窗口；Ctrl+C 结束。"""

import json
import math
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

import project_paths as paths
from lake import config as c

sys.path.insert(0, str(paths.REPO_ROOT / "client/src"))
from holoocean.environments import HoloOceanEnvironment

from lake.scenario import make_scenario

ROOT = Path(__file__).resolve().parent
SESSION_LOG_ROOT = paths.RUN_ROOT / "logs/simulator"


class BoundedLakeEnvironment(HoloOceanEnvironment):
    """Keep the native sensor/physics client but bound waits for a dead engine."""

    def __init__(self, *args, lake_process, **kwargs):
        self.lake_process = lake_process
        self.connection_timeout_s = 180
        super().__init__(*args, **kwargs)
        self.connection_timeout_s = 60

    @property
    def _timeout(self):
        code = self.lake_process.poll()
        if code is not None:
            raise ConnectionError(f"Owned UE process exited with code {code}")
        return self.connection_timeout_s


class LakeSession:
    """管理本次 UE 进程；统一动作/重置/水波接口，单位均为 SI。"""

    def __init__(
        self,
        waves=1,
        camera=False,
        lidar=True,
        single_boat=False,
        fps_limit=60,
        window_size=(1280, 720),
        headless=True,
        free_camera=False,
        traffic_boats=(),
    ):
        self.waves = float(waves)
        self.camera = camera
        self.lidar = lidar
        self.single_boat = single_boat
        self.traffic_boats = tuple(traffic_boats)
        if self.traffic_boats and self.single_boat:
            raise ValueError("Traffic requires a multi-boat session")
        self.fps_limit = int(fps_limit)
        if not math.isfinite(self.waves) or not 0 <= self.waves <= 2:
            raise ValueError("水波系数需在 0～2")
        if self.fps_limit < 0:
            raise ValueError("帧率上限不能为负数")
        if len(window_size) != 2 or any(
            type(value) is not int or value <= 0 for value in window_size
        ):
            raise ValueError("窗口尺寸必须是两个正整数")
        self.window_size = window_size
        self.headless = bool(headless)
        self.free_camera = bool(free_camera)
        if self.free_camera and self.headless:
            raise ValueError("Free camera requires a rendered session")
        if self.headless and self.camera:
            raise ValueError("Camera capture requires a rendered session")
        self._transport_failed = False

    def __enter__(self):
        import win32event

        session = str(uuid.uuid4())
        self.session_uuid = session
        log_path = SESSION_LOG_ROOT / f"{session}.log"
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = (
            paths.engine_command(c.MAP)
            + [
                "-windowed",
                "-ResX=" + str(self.window_size[0]),
                "-ResY=" + str(self.window_size[1]),
                "-NoSound",
                "-NoSplash",
                "-TicksPerSec=60",
                "-FramesPerSec=" + str(self.fps_limit),
                "-HolodeckUUID=" + session,
                "-LakeWaveScale=" + str(self.waves),
                "-abslog=" + str(log_path),
            ]
            + (["-LakeSingleBoat"] if self.single_boat else [])
        )
        if self.free_camera:
            raise ValueError(
                "The packaged game does not use the editor Python camera; use the default scene view."
            )
        if self.headless:
            command += ["-nullrhi", "-unattended"]
        command += self._engine_arguments()
        self.proc = subprocess.Popen(command)
        try:
            import psutil

            identity = dict(
                uuid=session,
                pid=self.proc.pid,
                birth=psutil.Process(self.proc.pid).create_time(),
                command=command,
                log=str(log_path),
                headless=self.headless,
                camera=self.camera,
                lidar=self.lidar,
                single_boat=self.single_boat,
                waves=self.waves,
                free_camera=self.free_camera,
                physics_tps=60,
                client_startup_timeout_s=180,
                client_tick_timeout_s=60,
            )
            log_path.with_suffix(".session.json").write_text(
                json.dumps(identity, indent=2) + "\n", encoding="utf-8"
            )
            deadline = time.monotonic() + 180
            while True:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"UE 提前退出，查看 {log_path}")
                try:
                    handle = win32event.OpenSemaphore(
                        0x1F0003, False, "Global\\HOLODECK_SEMAPHORE_CLIENT" + session
                    )
                    handle.Close()
                    break
                except Exception:
                    if time.monotonic() > deadline:
                        raise TimeoutError("等待 UE 启动超时")
                    time.sleep(0.3)
            self.env = BoundedLakeEnvironment(
                scenario=self._scenario(),
                start_world=False,
                uuid=session,
                ticks_per_sec=60,
                frames_per_sec=self.fps_limit,
                set_fps=True,
                set_tps=True,
                lake_process=self.proc,
            )
            self._lidar_sequences = {}
            self.state = self._normalize_state(self.env.tick())
            self.ticks = 0
            return self
        except BaseException:
            self.close()
            raise

    def _scenario(self):
        return make_scenario(self.camera, self.lidar, self.single_boat, self.traffic_boats)

    def _engine_arguments(self):
        return []

    def step(self, actions=None):
        # 未指定的船主动归零，避免上一次推力无意保持。
        actions = actions or {}
        unknown = set(actions) - set(self.env.agents)
        if unknown:
            raise ValueError("未知船名：" + str(unknown))
        valid = {}
        for name in self.env.agents:
            a = np.asarray(actions.get(name, [0, 0]), dtype=float)
            if a.shape != (2,) or not np.isfinite(a).all():
                raise ValueError("动作必须是两个有限推力值")
            valid[name] = np.clip(a, -c.THRUST_REVERSE, c.THRUST_FORWARD)
        for name, action in valid.items():
            self.env.act(name, action)
        try:
            self.state = self._normalize_state(self.env.tick())
        except TimeoutError, ConnectionError:
            self._transport_failed = True
            raise
        self.ticks += 1
        return self.state

    def _normalize_state(self, state):
        # HoloOcean flattens the state dictionary when a scenario has one agent.
        if len(self.env.agents) == 1:
            name = next(iter(self.env.agents))
            if name not in state:
                state = {name: state}
        # Native multi-agent snapshots also contain a scalar clock `t`.
        # The session contract exposes agents only; retain the clock on each
        # sample so physical traces never mistake metadata for a fifth hull.
        clock = state.get("t")
        state = {name: sample for name, sample in state.items() if name in self.env.agents}
        for name, sample in state.items():
            if not isinstance(sample, dict):
                continue
            sample["_dt"] = 1 / 60
            if clock is not None:
                sample["_time_s"] = float(clock)
            sensors = (
                getattr(self.env.agents[name], "sensors", {}) if name in self.env.agents else {}
            )
            lidar = sensors.get("Lidar")
            if lidar is not None:
                sequence = int(lidar._sensor_data_buffer[1])
                previous = getattr(self, "_lidar_sequences", {}).get(name, -1)
                sample["_lidar_captured"] = sequence != previous and sequence > 0
                sample["_lidar_sequence"] = sequence
                if not hasattr(self, "_lidar_sequences"):
                    self._lidar_sequences = {}
                self._lidar_sequences[name] = sequence
        return state

    def set_waves(self, scale):
        if not math.isfinite(scale) or not 0 <= scale <= 2:
            raise ValueError("水波系数需在 0～2")
        self.env.send_world_command("SetLakeWaves", [float(scale)])
        self.waves = scale

    def reset(self):
        try:
            self.env.reset()
            self.ticks = 0
            self.set_waves(self.waves)
            return self.step()
        except TimeoutError, ConnectionError:
            self._transport_failed = True
            raise

    def close(self):
        if hasattr(self, "proc") and self.proc.poll() is None:
            try:
                if hasattr(self, "env") and not getattr(self, "_transport_failed", False):
                    self.step({})
            except Exception:
                # 即使连接已经断开，也必须回收本次启动的 UE 进程。
                pass
            finally:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    self.proc.kill()

    def __exit__(self, *args):
        self.close()
