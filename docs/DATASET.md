# Dataset

The COCA dataset is hosted at [relacsdataset/COCA](https://huggingface.co/datasets/relacsdataset/COCA). To download and extract it to `data/COCA` (about 45 GB of archives):

```bash
bash scripts/download_dataset.sh data/COCA
```

This results in:

```
data/COCA/
├── train.json   # per-frame training annotations
├── test.json    # clip-level test annotations
├── train/       # training videos (.avi)
├── test/        # test videos (.mp4, 25 frames each)
└── archives/    # downloaded archives, can be deleted after extraction
```

Videos are matched to annotations by file name and searched recursively, so the layout inside `train/` and `test/` does not matter.

## Annotations

`train.json` has one row per video frame:

```json
"ParkingExit_1117_1_rep4": [[timestamp, distance, penalty, [infractions]], ...]
```

- `distance`: cumulative distance travelled along the route (meters)
- `penalty`: cumulative CARLA infraction-penalty multiplier (1.0 = no infraction)
- `infractions`: infractions active at that frame

Training targets are computed from these rows for each sampled clip (see `src/labels.py`).

`test.json` has one entry per test clip:

```json
"InvadingTurn_1445_0_rep3_1": {
    "distance_covered": 63.09,
    "infraction_penalty": 0.152,
    "state_value": 0.0435,
    "infractions": ["COLLISION_STATIC", "OUTSIDE_ROUTE_LANES_INFRACTION"]
}
```

- `distance_covered`: distance travelled during the clip (meters)
- `infraction_penalty`: penalty multiplier at the end of the clip divided by the one at its start
- `state_value`: `(r_0 + r_0 r_1 + r_0 r_1 r_2) / 3`, where `r_k` is the penalty ratio of the clip shifted by `8k` frames in the original episode
- `infractions`: infractions that occur during the clip

The model predicts six infraction types: `COLLISION_PEDESTRIAN`, `COLLISION_STATIC`, `COLLISION_VEHICLE`, `OUTSIDE_ROUTE_LANES_INFRACTION`, `STOP_INFRACTION` and `TRAFFIC_LIGHT_INFRACTION`. Other types in the annotations are ignored.
