# Improvements made after the first version (18 Dec)

## In one line
The safety map got much safer. Two other changes give more answers, but not better ones, so they are optional.

| Change | What got better | What it cost | Used by default? |
|---|---|---|---|
| **0.6 m safety margin** on the map (4.7) | Blocked squares wrongly called free: 8.8% to 1.5% (SGBM) | Slightly less of the map is marked known | **Yes** |
| **Tuned SGBM** | Answers for 93-97.5% of the picture instead of 84% | Each answer a bit less exact | No |
| **AI gap filling** | Answers everywhere; finds more blocked squares (46% to 51%) | More false alarms; slightly more blocked squares called free (1.5% to 2.2%) | No |
| **New score** that counts "no answer" as wrong | Fairer comparison | - | Yes |
| **Automatic checks (tests)** | Mistakes in the code are caught early | - | Yes |

## How the gap filling works
Stereo leaves holes. The one-camera AI has no holes but does not know real distances. We adjust the AI's answer until it matches stereo where both exist, then use it only in the holes. Typical error in the holes: 8%.

## Tried but not used
- Taking a "nearest part" distance for cars gives smaller numbers, but it measures a different thing.
- Averaging SGBM and RAFT-Stereo did not help.
- The reason cars read 3-5% too far is still not known, so we did not "correct" it.

## How the settings were checked
Tuned SGBM was adjusted on 50 scenes and checked on 100 others. The safety margin was chosen on scenes that are also used for scoring, so it may look slightly better than it will on new data.
