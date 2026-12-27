# What is in this folder, in plain language

Each sub-folder belongs to one task. `.png` files are pictures, `.csv` files are tables (open in Excel), `.ply` files are 3D models, and `.txt` files are the program's printed log. Longer explanations are in [reports](../reports/README.md).

## Pictures

| File | What you are looking at | How to read it |
|---|---|---|
| `4_1/kitti_*.png` | One street scene, then each method's distance map | **Red = near, blue = far, white = no answer.** Compare each map with "ground truth" (the answer key, which looks dotted because the laser only hits some places) |
| `4_1/middlebury_bicycle1.png` | The same for an indoor scene with a bicycle | Same colours |
| `4_2/*.png` | Standard method against AI methods | Same colours. AI maps have no holes, which does not mean they are right |
| `4_3/*_topdown.png` | The 3D model seen from straight above | The car is at the bottom looking up. Black areas are places with no data |
| `4_3/*_raw_chase.png`, `*_filtered_chase.png` | The 3D model seen from behind and above, before and after cleaning | "Filtered" should have fewer stray dots |
| `4_4/objects_*.png` | Left: cars outlined with the true distance. Right: map from above | Black cross = truth. Coloured dots = each method. The bar is the "give or take". The red square is the guessed middle of the car |
| `4_5/boxes_*.png` | Left: 3D boxes drawn on cars. Right: boxes seen from above | Red = from our depth, black dashed = from the answer key. The closer they overlap, the better |
| `4_6/example_track.png` | A **made-up** cone track | Green dashed = true middle, black = our estimate, grey = estimated width |
| `4_6/sensitivity.png` | How the error changes when conditions get worse | Lower is better. Read with the success rate: a low error can just mean only easy cases succeeded |
| `4_7/grid_*.png` | Safety maps from above | Green = free, red = blocked, orange = probably blocked, grey = unknown. Compare with the first map (answer key) |

`lab/estimated_vs_true.png`: our lab photos. Each dot is one photo pair; on the dashed line means exactly right. `lab/calibrated/` has the same files using the camera calibration (the better result). See `reports/lab_test.md`.

## Tables

| File | Content |
|---|---|
| `4_1/benchmark.csv`, `4_2/benchmark.csv` | One row per method |
| `4_3/benchmark_sgbm.csv` | One row per scene |
| `4_4/summary.csv` / `objects.csv` | Totals per method / one row per car |
| `4_5/summary.csv` / `boxes.csv` | Totals per method / one row per car |
| `4_6/summary.csv` / `sensitivity.csv` | Normal conditions / harder conditions |
| `4_7/summary.csv` / `summary_original_rule.csv` | Map scores with / without the safety margin |

## Column names

| Column | Meaning |
|---|---|
| `coverage_%` | Share of the picture that got an answer |
| `d1_%` / `d1_all_%` | Share clearly wrong, without / with "no answer" counted as wrong |
| `d1_common_%` | Share clearly wrong on pixels that every method answered |
| `epe_px` | Average error of the left-right shift, in pixels |
| `depth_mae_m`, `mae_0-10m` | Average distance error in metres (overall, or in that distance range) |
| `abs_rel`, `delta1_%` | Average error as a share of distance (0.08 = 8%) / share of answers within 25% of the truth |
| `runtime_ms` | Time in thousandths of a second |
| `x`, `y`, `z` | Metres forward, left, up, from the car's zero point |
| `x_near` | Distance to the nearest visible part |
| `sigma`, `centre_sigma` | The "give or take" |
| `gt_...` | Answer-key value |
| `err_x` | Our forward distance minus the true one (plus = we said too far) |
| `heading_deg` | Direction of the car's long side, in degrees |
| `success_%`, `lookahead_median_m` | How often a track line was produced / how far ahead it reaches |
| `known_%` | Share of the map marked free or blocked |
| `unsafe_free_%` | Of squares we called free, share that are really blocked |
| `occupied_called_free_%` | Of really blocked squares, share we called free (the most dangerous error) |
| `occupied_recall_%`, `occupied_precision_%` | Share of blocked squares found / share of our "blocked" that are right |
