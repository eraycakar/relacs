"""Clip targets from per-frame annotations: [timestamp, distance, penalty, infractions]."""

import math
import random

INFRACTION_TYPES = [
    "COLLISION_PEDESTRIAN",
    "COLLISION_STATIC",
    "COLLISION_VEHICLE",
    "OUTSIDE_ROUTE_LANES_INFRACTION",
    "STOP_INFRACTION",
    "TRAFFIC_LIGHT_INFRACTION",
]
DISTANCE_SCALE = 100.0
STATE_VALUE_HORIZON = 3

TARGET_DISTANCE, TARGET_PENALTY, TARGET_STATE_VALUE = 0, 1, 2
TARGET_INFRACTIONS = slice(3, 3 + len(INFRACTION_TYPES))


def pad_rows(frames, length):
    if len(frames) >= length:
        return frames
    return list(frames) + [frames[-1]] * (length - len(frames))


def window_statistics(frames, start, num_frames):
    """Distance, penalty ratio and infractions of a window, relative to the frame before it."""
    end = start + num_frames
    ref = frames[start - 1] if start > 0 else frames[0]
    last = frames[end - 1]

    distance = last[1] - ref[1]
    penalty_ratio = 1.0 if ref[2] == 0 else last[2] / ref[2]
    infractions = [
        int(any(name in frames[f][3] for f in range(start, end))) for name in INFRACTION_TYPES
    ]
    return distance, penalty_ratio, infractions


def clip_targets(frames, start, num_frames):
    """[distance / 100, penalty ratio, state value, *infractions] of a clip.

    state value = (r_0 + r_0 r_1 + r_0 r_1 r_2) / 3, with r_k the penalty ratio of the clip
    shifted by k * num_frames / 2 frames.
    """
    stride = num_frames // 2
    frames = pad_rows(frames, start + num_frames + stride * (STATE_VALUE_HORIZON - 1))

    distance, penalty_ratio, infractions = window_statistics(frames, start, num_frames)
    ratios = [penalty_ratio] + [
        window_statistics(frames, start + k * stride, num_frames)[1]
        for k in range(1, STATE_VALUE_HORIZON)
    ]
    state_value = sum(math.prod(ratios[: k + 1]) for k in range(STATE_VALUE_HORIZON))
    state_value /= STATE_VALUE_HORIZON

    return [distance / DISTANCE_SCALE, penalty_ratio, state_value, *infractions]


def sample_clip_start(frames, num_frames, rng=random):
    """Centres the clip on an infraction (penalty drop) if there is one, else samples uniformly."""
    num_rows = len(frames)
    if num_rows <= num_frames:
        return 0

    penalty_drops = [i for i in range(1, num_rows) if frames[i][2] < frames[i - 1][2]]
    if penalty_drops:
        start = rng.choice(penalty_drops) - num_frames // 2
    else:
        start = rng.randint(0, num_rows - num_frames)
    return min(max(start, 0), num_rows - num_frames)
