# Stage 4: Depth estimation and 3D scene understanding

Depth from stereo and single-camera networks, 3D point clouds, object distances, a cone-track pipeline and a local occupancy grid, built and scored on public data (KITTI 2015 stereo, Middlebury Bicycle1) for an autonomous-vehicle computer-vision project.

| Task | What it does | Script | Report |
|---|---|---|---|
| 4.1 | Classical stereo (BM, SGBM, tuned SGBM) benchmark | `src/run_4_1.py` | `reports/4_1.md` |
| 4.2 | Learned stereo (RAFT-Stereo) and monocular depth (Depth Anything V2) | `src/run_4_2.py` | `reports/4_2.md` |
| 4.3 | Metric point clouds in the vehicle frame, road-plane check | `src/run_4_3.py`, `src/view_cloud.py` | `reports/4_3.md` |
| 4.4 | Range and 3D position of objects, with uncertainty | `src/run_4_4.py` | `reports/4_4.md` |
| 4.5 | 3D boxes and heading from visible points (no 3D labels to score against) | `src/run_4_5.py` | `reports/4_5.md` |
| 4.6 | 3D cone localization and track centreline (simulated cones only) | `src/run_4_6.py` | `reports/4_6.md` |
| 4.7 | Local occupancy grid | `src/run_4_7.py` | `reports/4_7.md` |
| - | Improvement pass | | `reports/5_improvements.md` |

Not done yet: 4.2 motion-based triangulation, a pretrained 3D detector for 4.5, and running 4.6 on real cone detections. Test on our own lab photos (the photos are not included): `reports/lab_test.md`. Reports in plain language: `reports/README.md`. Guide to the pictures and tables: `outputs/README.md`.

## Setup
Python 3.13 on Windows was used. Datasets, weights and RAFT-Stereo are **not** in this repository.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

1. **KITTI 2015 stereo** (`data_scene_flow.zip`, `data_scene_flow_calib.zip`, plus the object-map and velodyne-calibration folders) and **Middlebury 2014 `Bicycle1-perfect.zip`**: download from their official sites into the project folder, then `python src/prepare_data.py` unpacks what is needed into `data/`.
2. **RAFT-Stereo**: `git clone https://github.com/princeton-vl/RAFT-Stereo third_party/RAFT-Stereo`, and put the Scene Flow weights at `models/raftstereo-sceneflow.pth`.
3. **Depth Anything V2 Small** (relative, metric outdoor, metric indoor), Hugging Face `-hf` versions, into `models/`.

Run the tasks in order (4.4 creates the depth caches that 4.7 reads):
```powershell
python src/run_4_1.py
python src/run_4_2.py
python src/run_4_3.py
python src/run_4_4.py
python src/run_4_5.py
python src/run_4_6.py
python src/run_4_7.py
```
Tests (no data or models needed, except one check that is skipped without KITTI calibration):
```powershell
python -m unittest discover tests -v
```

## Layout
- `src/stereo.py`, `src/deep.py`: depth estimators. `src/completion.py`: fill stereo holes with a scaled network.
- `src/pointcloud.py`: back-projection into the vehicle frame (x forward, y left, z up, origin at the LiDAR).
- `src/objects.py`, `src/occupancy.py`, `src/track.py`, `src/sim_cones.py`: object ranges, grid, cone pipeline and its simulator.
- `outputs/`: figures and CSV summaries from the runs. `reports/`: write-ups with results and limitations.

## Honest status
Numbers are measured on KITTI's 200 training pairs against LiDAR-derived reference depth. The cone pipeline is tested on a simulator with assumed noise, not real cones. Several design choices were checked on the same frames used for scoring; each report says where.

## Data licences
The repository licence covers the code. The example figures in `outputs/` contain images from, or derived from, the KITTI benchmark (CC BY-NC-SA 3.0, non-commercial) and the Middlebury 2014 stereo dataset; they remain under their owners' terms and should be credited when reused.
