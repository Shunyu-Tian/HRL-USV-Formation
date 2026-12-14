"""紧凑湖区统一参数。长度米、质量千克、惯量千克平方米、推力牛顿。"""

import math

MAP = "/Game/FormationHarbor/Maps/FormationLake_Compact"
BASE = "/Game/FormationHarbor/Compact"
LENGTH = 1.2
BEAM = 0.65
PONTOON_OFFSET = 0.245
PONTOON_BEAM = 0.16
BOTTOM_BEAM = 0.06
HULL_HEIGHT = 0.24
WATER_DENSITY = 997.0
MASS_ITEMS = [
    ("左浮筒", 2.5, (0, -0.245, 0.12), (1.2, 0.16, 0.24)),
    ("右浮筒", 2.5, (0, 0.245, 0.12), (1.2, 0.16, 0.24)),
    ("甲板与连接梁", 2.0, (0, 0, 0.28), (0.8, 0.56, 0.05)),
    ("低置电池", 5.0, (0, 0, 0.14), (0.35, 0.28, 0.10)),
    ("左电机", 0.7, (-0.50, -0.245, 0.08), (0.12, 0.08, 0.12)),
    ("右电机", 0.7, (-0.50, 0.245, 0.08), (0.12, 0.08, 0.12)),
    ("艏部左设备配重", 0.7, (0.50, -0.245, 0.08), (0.12, 0.08, 0.12)),
    ("艏部右设备配重", 0.7, (0.50, 0.245, 0.08), (0.12, 0.08, 0.12)),
    ("桅杆与传感器", 1.2, (0, 0, 0.51), (0.10, 0.10, 0.38)),
    ("计算与配电", 2.0, (0, 0, 0.33), (0.25, 0.22, 0.10)),
]
MASS = sum(x[1] for x in MASS_ITEMS)
COM = tuple(sum(m * p[i] for _, m, p, s in MASS_ITEMS) / MASS for i in range(3))
INERTIA = []
for i in range(3):
    j, k = [n for n in range(3) if n != i]
    INERTIA.append(
        sum(
            m * ((s[j] ** 2 + s[k] ** 2) / 12 + (p[j] - COM[j]) ** 2 + (p[k] - COM[k]) ** 2)
            for _, m, p, s in MASS_ITEMS
        )
    )
EFFECTIVE_LENGTH = LENGTH * (0.7 + 0.3 * (1 + 0.15) / 2)
A = (PONTOON_BEAM - BOTTOM_BEAM) / (2 * HULL_HEIGHT)
DRAFT = (
    -BOTTOM_BEAM + math.sqrt(BOTTOM_BEAM**2 + 4 * A * MASS / (WATER_DENSITY * 2 * EFFECTIVE_LENGTH))
) / (2 * A)
THRUST_FORWARD = 12.0
THRUST_REVERSE = 8.0
THRUSTERS = [(-0.50, -0.245, 0.055), (-0.50, 0.245, 0.055)]
SENSORS = {"GPS": (-0.04, 0, 0.70), "IMU": COM, "Camera": (0.13, 0, 0.51), "Lidar": (0.02, 0, 0.62)}
SPACING = 2.0
YAW = 45.0
FLEET_CENTER = (-26.0, -27.0)
STARTS = []
for f, s in [(1, -1), (1, 1), (-1, -1), (-1, 1)]:
    q = math.sqrt(0.5) * SPACING / 2
    STARTS.append((FLEET_CENTER[0] + q * (f - s), FLEET_CENTER[1] + q * (f + s), -DRAFT))
COLORS = [
    (1.0, 0.22, 0.025, 1),
    (0.02, 0.38, 0.85, 1),
    (0.05, 0.62, 0.25, 1),
    (0.85, 0.12, 0.14, 1),
]
LAKE_RADIUS = 40.0
OUTER_RADIUS = 67.0
MOUNTAIN_HEIGHT = 14.0
LAKE_DEPTH = 3.0
START = (*FLEET_CENTER, 0.0)
GOAL = (25.0, 27.0, 0.0)
# 校准量来自 UE 水下网格测量，使凹凸岸线的实际最窄断面接近目标宽度。
GATES = [
    {
        "name": "Gate01",
        "center": (-13.0, -13.0),
        "width": 2.5,
        "rx": 9.0,
        "ry": 3.4,
        "inset_m": 0.04843,
        "lateral_offset_m": -0.04887,
    },
    {
        "name": "Gate02",
        "center": (13.0, 13.0),
        "width": 1.8,
        "rx": 8.8,
        "ry": 3.2,
        "inset_m": 0.48473,
        "lateral_offset_m": 0.27611,
        "bank_adjustments": {"West": (-1.75, 0.77), "East": (-0.75, 0.22)},
    },
]
# 其余岛屿的位置与当前已保存的 FormationLake_Compact UE 关卡同步。
# 训练后端和编辑器后端必须使用同一份中心坐标，否则策略会在错误的
# 岛屿布局上收敛，进入 UE 后路线会明显偏离。
EXTRA_ISLANDS = [
    ("Island_West", -29, 5, 5.5, 3.0, 3.0, 12),
    ("Island_North", -14, 20, 5.0, 3.0, 3.8, 35),
    ("Island_East", 0.2, 2.4, 4.5, 3.2, 2.8, 65),
    ("Island_South", 20.3, 20.6, 5.4, 3.2, 2.7, 10),
    ("Island_Central", 13.3, -14, 3.7, 2.5, 2.6, 20),
]
# 单船从西南到东北角，经过两处通道。Gate01 出口后向北侧留出
# 一条几何缓冲带，绕开 Island_East 的西北边，再回到中央航线。
ROUTE = [
    START,
    (-20, -20, 0),
    (-13, -13, 0),
    (-6, -6, 0),
    (-3, -4, 0),
    (0, 0, 0),
    (6, 6, 0),
    (13, 13, 0),
    (15, 23, 0),
    (21, 27, 0),
    GOAL,
]
# 两列编队总宽约 2.65 米；安全距离属于实验配置，并非人为阻挡船的墙。
FORMATION_MARGIN = 0.20
WAVES = {
    "amplitude1_m": 0.012,
    "amplitude2_m": 0.006,
    "wavelength1_m": 3.2,
    "wavelength2_m": 1.7,
    "direction1_deg": 25.0,
    "direction2_deg": 105.0,
    "scale": 1.0,
}
