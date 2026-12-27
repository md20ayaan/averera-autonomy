# Improvement pass (18 Dec 2026)

Goal: review the whole Stage 4 code and improve accuracy and outputs where a measured gain exists. Everything below was scored on the same KITTI frames and the same LiDAR-derived reference as the original results. Things that did not help are listed too.

## What changed

| # | Change | Where | Effect |
|---|---|---|---|
| 1 | **Safety margin in the occupancy grid**: a cell is free only if no obstacle point is in it or within 3 cells (0.6 m) | `occupancy.py`, `run_4_7.py` | Occupied cells wrongly called free: SGBM 8.8% to 1.5%, RAFT-Stereo 14.3% to 3.7%. Costs about 3 points of known area; recall and precision unchanged. **Now the default.** |
| 2 | **Tuned SGBM** (window 7, stronger smoothness, left-edge padding, two flavours) | `stereo.py` (`make_sgbm_tuned`) | Coverage 83.9% to 93.3% (conservative) or 97.5% (dense); D1-all 19.5% to 11.2% / 9.1%; same speed. Not the default (see below). |
| 3 | **Network hole filling**: fit Depth Anything's relative depth to the stereo depth of the same frame (no ground truth), use it only where stereo has no answer | `completion.py` | 100% coverage. Median depth error in the filled holes 8.0% (against 10.5% for the network's own metric model). Occupancy recall 46 to 51%, precision 81 to 77%. Optional. |
| 4 | New metric **D1-all** (missing pixels count as wrong) | `run_4_1.py` | Fairer to methods that answer more pixels. |
| 5 | Tests (15, no data needed except one skipped check) and pinned library versions | `tests/`, `requirements.txt` | Guards geometry, occupancy rules, hole filling and the cone pipeline. |

## Details and honest caveats

**Why the margin works.** Stereo places the edge of an obstacle 20-60 cm from where it really is. A cell right beside a car often has only ground points, so it was called free even though part of the car was in it. Keeping 0.6 m clear around every obstacle point removes most of these. The margin was chosen from 1, 2, 3 cells on every second frame (the same frames used for scoring), so 3 cells is a sensible default, not a proven optimum. Wider margins would trade more unknown area for slightly fewer errors.

**Tuned SGBM: more answers, not better answers.** Parameters were tuned by coordinate descent on 50 even KITTI frames and checked on 100 odd frames (D1-all 18.9% to 8.8%, missing pixels 15.4% to 2.3%). On the answers it gives, though, the tuned versions are slightly less accurate than the original (D1 on own pixels 4.4% to 5.1% / 6.9%; depth error 1.52 m to 1.59 / 1.87 m). In the occupancy grid the dense version also called more occupied cells free than the original did. So the original SGBM stays the default for safety-relevant uses; the tuned one is for when coverage matters more (for example filling a point cloud). On Bicycle1 the plain white backdrop still produces wrong values; no setting fixed that.

**Hole filling.** The scaled network fills areas stereo cannot see (plain road, sky-adjacent edges) with 8% median depth error. It raises how many occupied cells are found but also adds some false occupied cells (precision down 4 points) and slightly more wrongly-free cells (1.5% to 2.2% with the margin). Use it where completeness matters, not as the only source for clearing space. Fit quality depends on enough trusted stereo pixels (at least 500 between 2 and 60 m); otherwise the function returns stereo unchanged.

**Tried, not adopted.**
- *Other object-range statistics (4.4)*: using the 10th percentile instead of the median gives a lower median error (0.38 m against 0.68 m), but only because both the estimate and the reference move towards the nearest surface. It measures a different thing (the closest surface point), so the reported median was kept. Averaging SGBM and RAFT depth gave no gain over either alone. Mask erosion of 0, 2 or 5 pixels made little difference.
- *The +3-5% far-bias in object range*: still unexplained. It appears in all methods and partly reflects KITTI's reference, so it was not "corrected".
- *Loosening the occupied threshold*: raises recall but lowers precision; left at 3.

## Not done in this pass
- 4.2 motion-based triangulation (needs extra KITTI raw data, not downloaded).
- 4.5 3D boxes and the integration with Parth's masks and cone detections and Neer's rig calibration (waiting for their deliverables).
- The cone-track results (4.6) are still simulated only.

## Reproduce
```powershell
python src/run_4_1.py
python src/run_4_7.py
python -m unittest discover tests -v
```
