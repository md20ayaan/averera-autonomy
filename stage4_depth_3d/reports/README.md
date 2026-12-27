# Reports, in plain language

## Where we stand (27 Dec)

We can take a left and right road picture and turn it into distances, a 3D model, car distances and boxes, and a map of free and blocked ground. All of this works on public data (KITTI). It has now been tried on our own lab photos ([lab test](lab_test.md): bottle and funnel distances within about 3% using Neer's camera calibration), but not with a fixed two-camera setup or real cones.

| Task | State | Outcome |
|---|---|---|
| 4.1 Standard stereo | Done | SGBM beats BM |
| 4.2 AI depth | Mostly done | AI stereo is more exact up close but slow; one camera is weakest. Moving-camera depth not done |
| 4.3 3D model | Done | Road comes out level and at the right height; near points within about 10 cm |
| 4.4 Car distance | Done | Typical error 0.7 m (3.4%) |
| 4.5 3D boxes | First version | Heading usually agrees within 2 degrees; correctness not provable yet; ready-made 3D AI not tried |
| 4.6 Cone track | Simulation only | Track middle within about 15 cm up to 20 m |
| 4.7 Safety map | Done | Blocked ground wrongly called free: 1.5% |

## What we use, and why

| Choice | Reason |
|---|---|
| **SGBM stereo** for distances | Car distances as good as the AI method (0.68 m) and about 75 times faster |
| **Original SGBM settings**, not the tuned ones | Tuned gives more answers, but each is less exact and the dense version called more blocked ground free |
| **0.6 m safety margin** on the map | Cut blocked ground wrongly called free from 8.8% to 1.5% |
| **RAFT-Stereo** only for offline checking | Fills every pixel but takes about 3 s per picture pair |
| **Not** one-camera depth for safety | Blocked ground wrongly called free 11.5% of the time |
| AI gap filling: optional, off | Finds more obstacles but raises false alarms and wrong "free" slightly |
| Cones by stereo (for now) | Best or close to best in simulation up to 35 m; to be rechecked on real cones |

## Why we have not gone further
- **Our own camera and cones:** Neer's single-camera calibration is in use for the lab test. Still waiting for a fixed two-camera setup, and cone and road data from teammates.
- **Moving-camera depth and ready-made 3D AI:** need extra downloads and have not been done.

## Details
| Read | Question it answers |
|---|---|
| [4.1](4_1.md) | How well do the standard two-camera methods measure distance? |
| [4.2](4_2.md) | Do AI (neural network) methods do better? |
| [4.3](4_3.md) | Can we turn the picture into a 3D model of the scene? |
| [4.4](4_4.md) | How far away is each car? |
| [4.5](4_5.md) | Can we draw a 3D box around each car and tell which way it points? |
| [4.6](4_6.md) | Can we find the track between traffic cones? |
| [4.7](4_7.md) | Which ground is safe, which is blocked, and which have we not seen? |
| [Improvements](5_improvements.md) | What did we improve afterwards? |

Pictures and tables are explained in [outputs/README.md](../outputs/README.md).

