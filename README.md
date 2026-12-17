# Topology-Reconfigurable and Role-Adaptive Formation Control: Team-Size-Generalizable Reinforcement Learning for Multi-USV Systems

Source code for the paper's **40-dimensional navigation / 45-dimensional upper formation** implementation. The reference native integration controls four underactuated USVs. This repository contains source and configuration only: pretrained weights, replay buffers, training/test measurements, logs, videos, result tables, Unreal assets and packaged simulators are not distributed here.

## Architecture

1. A frozen 40D TD3 navigation actor produces surge-speed and yaw-rate references. Each vessel has its own sensor memory and PD controller. Navigation has a 0.1 s period; physics advances synchronously at 60 Hz.
2. USV_01 is the fixed physical leader and navigates to the mission goal. Its actor is not trained by the formation learner.
3. AHC reconstructs the deputy and parent-child graph. The three nonleaders use a role-conditioned, parameter-shared upper TD3 policy with 45D observations. Its 0.5 s action specifies local navigation waypoints.
4. Annular, parent-sector, LiDAR and temporal direction constraints project the waypoint. The normal 30° turn limit and minimum-safe-parent-turn fallback are retained. The deployed EP2800 contract also contains its recorded dual-parent sector expansion; this is a separate parameter from temporal direction slew.
5. The frozen navigator follows the waypoints. A local LiDAR APF residual protects all four vessels in the paper evaluation configuration. The leader speed cap remains 0.5 m/s in this EP2800 configuration.

## Files

| Directory / file | Purpose |
|---|---|
| `paper.py` | 40D/45D code check, upper training and evaluation entry point |
| `navigation/agent.py` | Lower TD3 actor, twin critics and updates |
| `navigation/observation.py`, `navigation/sensors/` | Exact 40D encoding and LiDAR processing |
| `navigation/run.py`, `navigation/replay*.py`, `navigation/hindsight.py` | Lower navigation training and replay |
| `navigation/reward.py`, `navigation/configs/` | Lower rewards and parameters |
| `formation/numeric_td3.py` | Paper's scaled upper actor/critics, TD3 losses and updates |
| `formation/training.py` | Shared nonleader learner and episode loop |
| `formation/topology.py`, `formation/observations.py` | AHC and upper observations |
| `formation/rewards.py` | Formation, safety, arrival and time rewards |
| `formation/waypoints.py`, `formation/safe_waypoints.py` | Waypoint generation and feasibility constraints |
| `paper_runtime/navigation40.py` | Frozen 40D actor / native PD integration |
| `paper_runtime/interventions.py`, `paper_runtime/sector_runtime.py` | Original APF residual and sector installation |
| `formation/backends/`, `src/`, `client/` | Synchronous native physics, sensor transport and HoloOcean client |
| `scenes/` | Static scene geometry, map identifiers and programmed NPC routes; these are environment definitions, not rollout data |
| `evaluation/` | Physical-contact contract, trajectory recording and metric definitions |
| `reference/parallel_training/` | Original parallel upper-training source for reference; machine-specific historical orchestration is not the portable entry point |

The earlier 74D navigation model, its learning implementation, and comparison methods A/B/C are excluded. `formation/td3.py` supplies the shared upper action primitives; the deployed installer selects `formation.numeric_td3.TD3` for learning/inference.

## Installation and source-only check

Use a Python environment with compatible PyTorch, NumPy and SciPy releases. The source-only check was validated with the project's existing Windows/Python 3.14 runtime; a fresh dependency installation and a complete new training campaign are separate validation steps.

```powershell
python -m pip install -r requirements.txt
python paper.py check
```

The check requires no simulator or weights. It verifies configuration and network interfaces, not navigation success or training convergence.

## External files required to run native physics

Supply a compatible HoloOcean Windows four-map runtime and set:

```powershell
$env:HOLOOCEAN_FLEET_PACKAGE = 'D:/your-runtime-package'
```

The package must contain `simulator/Windows/Holodeck/Binaries/Win64/Holodeck.exe`. Scene identifiers in `scenes/fleet_maps.json` must be available in the installed build. Engine binaries and Unreal assets remain separately licensed.

Place the frozen **40D EP1860 navigation checkpoint** at `checkpoints/navigation.pt`. Its identity is checked against `configs/navigation_identity.json`. To evaluate the selected **EP2800 upper actor**, also provide `checkpoints/formation.pt` containing the original `actor` state dictionary. Neither checkpoint is included in Git. A fresh upper training run needs the lower navigation checkpoint but does not require pretrained upper weights.

```powershell
python paper.py train --scene 4-04 --episodes 1000 --out runs/train40
python paper.py evaluate --scene 4-04 --episodes 10 --out runs/evaluate40
```

Resume requires a complete upper training checkpoint, not an actor-only file:

```powershell
python paper.py train --resume runs/train40/latest.pt --episodes 1000 --out runs/resumed40
```

Use the actual checkpoint filename emitted by your run. Outputs must be fresh directories. Change `configs/formation.json` to configure the task, reward, TD3 update settings, horizon and spacing. Scene start positions are converted from the packaged reference to 5 m adjacent spacing. The default goal region is 8 m and the default episode limit is 500 s.

Lower navigation training retains its own preparation, map-acceptance and checkpoint-continuation contracts in `navigation/contract.py`. Prepare the scene geometry and distance fields using `navigation/tools/` and use `navigation/run.py` from a configured environment. Its outputs and acceptance records are local inputs, deliberately not published. The historical parallel scripts are preserved under `reference/`; their archived workstation paths must be adapted before use.

## Evaluation definitions and limits

Physical contact terminates evaluation; a negative 0.8 m circular-envelope clearance is recorded separately and is not itself a physical-contact event. Formation error uses the executed AHC parent-child distances. Normalized error is the metre-valued time-average error divided by 5 m and multiplied by 100. Curvature uses consecutive 0.1 s triplets, averages valid windows per vessel and then averages four vessels. Chords shorter than 1 mm are excluded and counted.

Clearance and completion-time aggregation uses successful episodes. Path lengths must be separated into success and failure populations. Repeating fixed starts, scene and NPC routes does not produce independent randomized scenarios; recorded seed labels do not control the native physics RNG.

The source organization adapts the former shared backend to actual 40D frames and repository-relative paths. Actor weights, TD3 equations, reward equations, action projection, APF and PD implementations are preserved. Native behavior after relocation requires validation with your external simulator and checkpoints. No fresh native evaluation or learning result is claimed for this source-only export.

## Third-party code

The bundled HoloOcean Python client and native interface code retain their original notices. See `THIRD_PARTY_LICENSES/`. No new license grant is implied for Unreal Engine binaries/assets or independently licensed dependencies. The repository does not declare a publication venue, acceptance status or fabricated paper citation.
