import json
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from cosmos_tokenizer.utils import resize_video
from src.labels import clip_targets, sample_clip_start

FRAME_SIZE = (256, 512)
VIDEO_EXTENSIONS = (".avi", ".mp4")


def read_video(filepath):
    """Returns uint8 RGB frames of shape (T, 256, 512, 3)."""
    cap = cv2.VideoCapture(filepath)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (2 * FRAME_SIZE[1], 2 * FRAME_SIZE[0]), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise IOError(f"Could not read {filepath}")
    return resize_video(np.stack(frames), short_size=FRAME_SIZE[0])


def find_videos(video_dir):
    """Maps video name -> path for all videos under video_dir (searched recursively)."""
    videos = {}
    for root, _, files in os.walk(video_dir):
        for f in files:
            if f.endswith(VIDEO_EXTENSIONS):
                videos[os.path.splitext(f)[0]] = os.path.join(root, f)
    return videos


def pad_frames(video, length):
    """Pads a (T, H, W, C) video to `length` frames by repeating its last frame."""
    if len(video) >= length:
        return video
    return np.pad(video, ((0, length - len(video)), (0, 0), (0, 0), (0, 0)), mode="edge")


class TrainDataset(Dataset):
    def __init__(self, annotation_file, video_dir, num_frames=16, num_segments=5):
        with open(annotation_file) as f:
            self.annotations = json.load(f)
        videos = find_videos(video_dir)
        missing = [n for n in self.annotations if n not in videos]
        if missing:
            raise FileNotFoundError(f"{len(missing)} annotated videos not found in {video_dir}, e.g. {missing[:3]}")
        self.names = sorted(self.annotations)
        self.paths = [videos[n] for n in self.names]
        self.num_frames = num_frames
        self.num_segments = num_segments
        self.stride = num_frames // 2

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        """Returns `num_segments` clips of shape (S, T, H, W, 3), their targets (S, 9) and the video name.

        A window of num_frames + (S - 1) * num_frames / 2 frames is sampled around an infraction (if any)
        and split into S overlapping segments with a stride of num_frames / 2.
        """
        name = self.names[index]
        video = read_video(self.paths[index])
        frames = self.annotations[name][: len(video)]

        length = self.num_frames + self.stride * (self.num_segments - 1)
        start = sample_clip_start(frames, length, random)
        window = pad_frames(video[start : start + length], length)

        offsets = [k * self.stride for k in range(self.num_segments)]
        clips = np.stack([window[o : o + self.num_frames] for o in offsets])
        targets = [clip_targets(frames, start + o, self.num_frames) for o in offsets]
        return torch.from_numpy(clips), torch.tensor(targets, dtype=torch.float32), name


class InferenceDataset(Dataset):
    """Full videos, padded so that windows of `num_frames` frames with step `stride` cover them exactly.

    Videos shorter than `min_frames` are first padded to `min_frames` frames.
    """

    def __init__(self, video_dir, num_frames=16, stride=16, min_frames=16):
        self.videos = sorted(find_videos(video_dir).items())
        self.num_frames = num_frames
        self.stride = stride
        self.min_frames = min_frames

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, index):
        name, path = self.videos[index]
        video = read_video(path)
        num_frames = len(video)
        length = max(num_frames, self.min_frames, self.num_frames)
        length = self.num_frames + -(-(length - self.num_frames) // self.stride) * self.stride
        video = pad_frames(video, length)
        return torch.from_numpy(np.ascontiguousarray(video)), num_frames, name
