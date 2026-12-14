"""四船、原始双推力及传感器配置；客户坐标 Y 与 UE 相反。"""

from holoocean.agents import AgentDefinition, HoloOceanAgent
from holoocean.spaces import ContinuousActionSpace

from lake import config as c


class CompactUSV(HoloOceanAgent):
    agent_type = "CompactUSV"

    @property
    def control_schemes(self):
        return [
            (
                "左右推力（N）",
                ContinuousActionSpace(
                    [2], low=[-c.THRUST_REVERSE] * 2, high=[c.THRUST_FORWARD] * 2
                ),
            )
        ]

    def get_joint_constraints(self, joint_name):
        return None


AgentDefinition._type_keys["CompactUSV"] = CompactUSV


def make_scenario(camera=False, lidar=True, single_boat=False, traffic_boats=()):
    agents = []
    for i, p in enumerate(c.STARTS):
        if single_boat and i != 0:
            continue
        sensors = [
            {
                "sensor_type": "DynamicsSensor",
                "sensor_name": "Dynamics",
                "Hz": 60,
                "configuration": {"UseCOM": True, "UseRPY": True},
            },
            {"sensor_type": "CollisionSensor", "sensor_name": "Collision", "Hz": 60},
        ]
        for name, typ, hz, params in [
            ("GPS", "GPSSensor", 10, {"Sigma": [0.05, 0.05, 0.10], "Depth": 0}),
            ("IMU", "IMUSensor", 60, {"AccelSigma": 0.02, "AngVelSigma": 0.002}),
            (
                "Camera",
                "CameraSensor",
                10,
                {
                    "CaptureWidth": 640,
                    "CaptureHeight": 360,
                    "FovAngle": 90,
                    "ExposureCompensation": 1.2,
                    "MotionBlurIntensity": 0,
                    "TicksPerCapture": 6,
                },
            ),
            (
                "Lidar",
                "RaycastLidar",
                10,
                {
                    "Channels": 16,
                    "Range": 45,
                    "PointsPerSecond": 24000,
                    "RotationFrequency": 10,
                    "UpperFovLimit": 15,
                    "LowerFovLimit": -20,
                    "HorizontalFov": 360,
                    "NoiseStdDev": 0.005,
                    "DropOffGenRate": 0.03,
                    "RandomSeed": 42 + i,
                },
            ),
        ]:
            if traffic_boats and i != 0:
                continue
            if name == "Camera" and not camera or name == "Lidar" and not lidar:
                continue
            x, y, z = c.SENSORS[name]
            sensors.append(
                {
                    "sensor_name": name,
                    "sensor_type": typ,
                    "Hz": hz,
                    "location": [x, -y, z],
                    "configuration": params,
                }
            )
        agents.append(
            {
                "agent_name": f"USV_{i + 1:02d}",
                "agent_type": "CompactUSV",
                "existing": True,
                "control_scheme": 0,
                "location": [p[0], -p[1], p[2]],
                "rotation": [0, 0, -c.YAW],
                "sensors": sensors,
            }
        )
    return {
        "name": "CompactFleet",
        "world": "FormationLake_Compact",
        "main_agent": "USV_01",
        "ticks_per_sec": 60,
        "frames_per_sec": 60,
        "env_min": [-70, -70, -4],
        "env_max": [70, 70, 30],
        "agents": agents,
    }
