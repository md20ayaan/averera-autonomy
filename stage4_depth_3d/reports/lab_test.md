# Test on our own lab photos (27 Dec)

## In one line
With two photos taken 113 cm apart and Neer's camera calibration, the bottle and funnel distances were typically within 10 cm (2-3%) and the person within 19 cm (4-5%). Guessing from a single photo was about 1.2 m too far.

## The photos
51 left/right pairs of a **person**, a **bottle** and a **funnel**, 1.7 m to 5.7 m away (3 to 10 floor tiles of 56.5 cm), taken with one phone moved sideways. Distances are taken to be from the phone to the front of the object. The photos are not stored in Git.

## What we did
1. We removed the lens distortion and took the camera's zoom strength (focal length) from **Neer's checkerboard calibration** (Stage 1). Nothing about the camera was tuned to the tile distances.
2. We worked out how the phone had turned between the two shots from points in the room.
3. Objects were marked by hand with rough boxes, then outlined automatically.

## Results: typical distance error

| Method | Person | Bottle | Funnel |
|---|---|---|---|
| Stereo, matching the whole object | 0.19 m (4.8%) | 0.10 m (3.2%) | 0.06 m (1.8%) |
| SGBM | 0.17 m (3.9%) | 0.10 m (3.1%) | 0.05 m (1.7%) |
| RAFT-Stereo (AI, two photos) | 0.17 m (3.7%) | 0.12 m (4.3%) | 0.04 m (1.6%) |
| Where the object meets the floor | 0.44 m (12%) | 0.46 m (18%) | 0.14 m (7%) |
| One photo (AI) | 1.21 m (29%) | 1.18 m (38%) | 1.23 m (43%) |

All 51 pairs were measured. Picture: `outputs/lab/calibrated/estimated_vs_true.png`. Every distance: `outputs/lab/calibrated/distances.csv`.

## Before and after calibration
The first run had no calibration, so the focal length was fitted to the person's tile distances. Its results are kept in `outputs/lab/`. With the calibration, bottle and funnel errors went down (SGBM: 0.14 to 0.10 m and 0.08 to 0.05 m) and the person's went up slightly (0.14 to 0.17 m), which is expected because the first run was tuned on the person.

## What this means
- **Two-photo methods work on our own photos**, and SGBM is again as good as the AI stereo method.
- **The one-photo AI cannot be trusted for distances here**: it put everything about 1.2 m too far.
- The floor-contact method needs the phone's tilt to be known. We assumed one tilt for all photos, which is probably why it is weaker.

## Keep in mind
- We **assumed** Neer's calibration is for the same phone, at the same zoom. This still needs to be confirmed.
- We have not seen the checkerboard photos or the calibration's error figure.
- The tilt for the floor-contact method was still set from the person photos.
- All photos come from the same room, phone and session.
- The "front of object" meaning of the tile distances is not confirmed.
- The object boxes were marked by hand. A real car needs an automatic detector.
- There are no cones, so task 4.6 is still tested only in simulation.

## What would make it better
Both cameras fixed on one bar and calibrated together, and the camera height and tilt written down.

## How to run
Unpack the photos into `data/lab/`, then:
```powershell
python src/run_lab.py --calibrated
```

Without `--calibrated` it repeats the first run.
