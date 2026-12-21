# KAHO Mission Planner and SITL validation

The completed run is [run_001](outputs/run_001/RESULTS.md). All new inputs, scripts and outputs live under this directory. The original KAHO directory is read in place, including the detector, manifest, validation cutoff and existing Stage 13 inference archives. The Windows host supplied an RTX 5050 and a working CUDA Python at `D:\Pytorch\venv\Scripts\python.exe`. The separate Mission Planner MCP environment supplies PyMAVLink. The supplied KAHO source tree has no Git revision. `lock.json` and `code_hashes.json` record the file digests. The [manuscript map](MANUSCRIPT_MAP.md) records the source versions and implementation choices.

## Run the completed stages

Run in a normal Windows PowerShell. The commands reuse installed environments. The GPU interpreter uses the existing KAHO vendored COCO and Ultralytics dependencies through the original loaders.

```powershell
Set-Location 'D:\IITP\kaho\mission-planner'
$kahoCode = '.\experiments\kaho_sitl_v1'
$kahoGpu = 'D:\Pytorch\venv\Scripts\python.exe'
python -B "$kahoCode\smoke.py" --gpu-python $kahoGpu
```

The smoke command runs arithmetic tests, scores one target against three donor histories using both receiver states, re-infers on GPU, checks the donor and receiver arrays, and generates the descriptive ranking plot. Test fixtures and software-only checks have their own outputs.

```powershell
python -B "$kahoCode\freeze.py"
python -B "$kahoCode\host_probe.py"
python -B -m unittest discover -s $kahoCode -p 'test_*.py' -v

# Optional if the existing, local Mission Planner Rover has a TCP 5762 listener.
& '.\.venv\Scripts\python.exe' -B "$kahoCode\telemetry.py"
& '.\.venv\Scripts\python.exe' -B "$kahoCode\telemetry.py" --version-ack

# Archived satellite replay, fresh engineering inference and annotation audit.
& $kahoGpu -B -u "$kahoCode\h1.py" --scope smoke
& $kahoGpu -B -u "$kahoCode\detector_smoke.py"
python -B "$kahoCode\audit_labels.py"
& $kahoGpu -B -u "$kahoCode\h1.py" --scope all
python -B "$kahoCode\analyze.py" --scope all
python -B "$kahoCode\selection_baselines.py"

# Historical reproduction and isolated mission-accounting checks.
& $kahoGpu -B -u "$kahoCode\continue_florence.py"
& $kahoGpu -B -u "$kahoCode\timing.py"
python -B "$kahoCode\mission_snapshot.py"
python -B "$kahoCode\report.py"
```

The full replay rescales no tiles and rescans every verified inference block with the existing COCO evaluator. Scoring takes several minutes on the supplied host. Each finished grid writes `evaluations.csv`. To resume after interruption, rerun the affected command with the same `--run` directory. The assay revalidates inputs and recomputes derived scores. To preserve an earlier run, use a new `--run` path for each command and run `freeze.py --run <new path>` first. Original files remain in their original directories.

An independent accelerated scorer reproduces the one-class COCO AP100 comparison with Numba. It uses the same IoU grid, matching order, stable confidence ties and 101 recall points. It verifies against the completed direct COCO blocks and stops on a discrepancy. The audit records the number and maximum metric difference. On this host use the Windows system Python for the comparison.

```powershell
python -B -u "$kahoCode\verify_fast_coco.py"
python -B "$kahoCode\verify_fast_coco.py" --refresh-reference
python -B "$kahoCode\analyze.py" --verified-accelerated
```

## Observed local links

| Vehicle | Vehicle ID | Mission Planner | Python collection | Camera |
|---|---:|---|---|---|
| Existing Windows ArduRover | 1 | 127.0.0.1 TCP 5760 | 127.0.0.1 TCP 5762, local process and MAVLink source checked | No verified image producer |

The passive collector matches the port owner to the local ArduRover process and filters MAVLink source system and component. Its separate `--version-ack` mode sends one read-only version request after verifying the simulator owner and heartbeat. Ports 5600 and 5601 were bound by the Mission Planner receiver. That alone supplies no images. The experiment targets local SITL only.

## Resume the camera stage

Start here from the regular Windows user terminal. The execution shell used for run_001 returned `Wsl/E_ACCESSDENIED`. This establishes an access blocker for that shell. It does not establish whether your normal terminal has an Ubuntu installation.

```powershell
wsl.exe --list --verbose
wsl.exe -d Ubuntu -- bash -lc 'command -v gz; command -v gst-launch-1.0; command -v sim_vehicle.py; python3 -c "from gz.transport13 import Node; from gz.msgs10.image_pb2 import Image; from gz.msgs10.odometry_pb2 import Odometry"'
```

Use the exact distro name from the first command if it differs from `Ubuntu`. Success prints the tools and imports all three message classes. If the distro opens with Gazebo or the Python bindings missing, install the Harmonic and ArduPilot Gazebo dependencies from the upstream instructions and repeat the exact probe. [ArduPilot Gazebo and camera setup](https://ardupilot.org/dev/docs/sitl-with-gazebo.html) · [Gazebo Transport 13 Python API](https://gazebosim.org/api/transport/13/python.html)

In Mission Planner use **DATA → Disconnect** to release the existing Rover link if connected. Then use **DATA → TCP → CONNECT**, host `127.0.0.1`, port `5850` for the planned one-copter MAVProxy link below. Use the DATA screen for telemetry and the PLAN screen for mission inspection. Keep its Simulation tab idle while running WSL SITL. The stock Gazebo runway is only a startup check. A residential development world, independently reviewed test worlds, visible-building labels and a shared sensor clock remain prerequisites for the camera experiment.

In each WSL terminal set the same Gazebo partition. The commands below target the upstream Iris example. Preserve the existing simulator checkout and work on an experiment copy of the model/world when adding the camera and odometry publishers.

```bash
export GZ_PARTITION=kaho_v1_u101 GZ_IP=127.0.0.1
KAHO_CODE=/mnt/d/IITP/kaho/mission-planner/experiments/kaho_sitl_v1
gz sim -v4 -r iris_runway.sdf
```

In a second WSL terminal, after Gazebo and the ArduPilot development environment are active, use:

```bash
export GZ_PARTITION=kaho_v1_u101 GZ_IP=127.0.0.1
sim_vehicle.py -v ArduCopter -f gazebo-iris --model JSON --sysid 101 --out tcpin:127.0.0.1:5850 --out udp:127.0.0.1:14601 --console
```

Check that Mission Planner displays the same simulated aircraft's heartbeat on `5850`. If Windows cannot reach that localhost port, first check `ss -ltn | grep 5850` inside WSL. Verify localhost forwarding from the regular Windows terminal before proceeding. These Gazebo and relay commands are resume instructions. They were unavailable in run_001. [ArduPilot SITL with Gazebo](https://ardupilot.org/dev/docs/sitl-with-gazebo.html) · [MAVProxy command options](https://ardupilot.org/mavproxy/docs/getting_started/starting.html)

Replace the runway example with a residential development scene and retain its SDF hash. Insert the supplied [camera and odometry SDF fragments](camera_fragments.xml) into the effective camera link and model respectively. In WSL inspect `gz topic -l` and check `gz topic -i -t /kaho/u101/image` and `gz topic -i -t /kaho/u101/odom`. Verify that odometry is reported in the world frame for the same aircraft and that both publishers stamp messages in Gazebo simulation time. Use the model's true body and camera names if they differ from the example. Use GStreamer for optional display. The evidence capture uses direct Gazebo Image and Odometry messages to preserve source timestamps.

```bash
export GZ_PARTITION=kaho_v1_u101 GZ_IP=127.0.0.1
KAHO_CODE=/mnt/d/IITP/kaho/mission-planner/experiments/kaho_sitl_v1
python3 "$KAHO_CODE/capture_gazebo.py" \
  --out "$KAHO_CODE/outputs/run_001/camera_u101_dev_capture01" \
  --aircraft u101 --image-topic /kaho/u101/image --odom-topic /kaho/u101/odom \
  --world-frame world --body-frame u101/base_link --camera-frame u101/downward_camera \
  --fov-rad 1.2 --camera-rpy-rad 0 1.57079632679 0 --camera-xyz-m 0 0 -0.03 \
  --extrinsic-source "$KAHO_CODE/camera_fragments.xml"
```

Expect at least one decoded 512 × 512 PNG, a pose row and an alignment lag within 50 ms. If alignment fails, verify that the odometry and image publishers use the same simulation clock and exact aircraft frame IDs. Preserve an independent valid pose sample and verify view orientation against the camera mount. Compare imagery before and after simulated motion and check visible house scale. Use a new capture directory on retry. A static camera smoke test cannot certify that changing a flown path changes the visible houses.

```powershell
& $kahoGpu -B "$kahoCode\infer_capture.py" "$kahoCode\outputs\run_001\camera_u101_dev_capture01"
```

Inspect the decoded RGB, overlay, pose trace and frame index. Freeze the detector after the separately labeled development scene. Approve a genuinely distinct scene split, visible footprint rules and persistent house IDs before any camera-based test scoring. The detector reads aligned observations. Ground-truth IDs stay in the evaluator.

## Multi-UAV continuation and cleanup

[Scene and mission manifest](worlds_and_missions.json) records what is planned and what is absent. Before a second simulated aircraft, give each aircraft a private controller endpoint (including a separate SITL instance and system ID), a documented camera namespace, verified spawn position and log directory. Exercise command and ACK system-ID matching only after confirming all listener owners and simulation identities. The reserved ports are a plan, not active sockets. The one-rover capture is the only live route verified here. No launch, arming, mode change, flight path or mission upload was issued by this validation.

The static solver checks a shared serialized link, incumbent interruption, unique cell commitments, time and energy constraints, the Eq. 67 terms and strict feasible unilateral improvements. Enumerated fixtures and fleet splits are engineering checks. They do not measure missed houses, coverage, flight energy, radio latency or reserve reliability. Flight scenario seeds, calibrated geolocation and a functioning simulator camera are needed before running the closed-loop comparison. The primary proposed comparison is full-region absolute house-count error at the same deadline versus the same scheduler with transfer and its knowledge term disabled. Coverage and safe return must be reported with that comparison.

Stop a capture with its time limit. Stop the WSL SITL, Gazebo and MAVProxy using Ctrl+C in the terminals where you started them, and disconnect Mission Planner from their telemetry endpoint. Preserve capture, logs, model and protocol hashes before relaunching. Use a new output path for another run.
