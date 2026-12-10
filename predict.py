import argparse
import json
import math
import statistics
import time

import torch
from loguru import logger as logging
from torch.utils.data import DataLoader

from src.data import InferenceDataset
from src.labels import DISTANCE_SCALE, INFRACTION_TYPES
from src.model import TOKENIZER_NAME, RelacsModel, build_tokenizer, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="RELACS inference")
    parser.add_argument("--video_dir", default="data/COCA/test")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="predictions.json")
    parser.add_argument("--tokenizer_dir", default=f"pretrained_ckpts/{TOKENIZER_NAME}")
    parser.add_argument("--num_frames", type=int, default=16, help="window length (multiple of 8)")
    parser.add_argument(
        "--protocol",
        choices=["paper", "windows"],
        default="paper",
        help="paper: pad to at least 3 * num_frames frames, overlapping windows with stride num_frames/2, "
        "state value averaged over windows; windows: non-overlapping windows, state value of the first window",
    )
    parser.add_argument("--max_windows", type=int, default=8, help="windows per forward pass")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def protocol_settings(protocol, num_frames):
    """Returns (stride, min_frames, state value aggregation) of an inference protocol."""
    if protocol == "paper":
        return num_frames // 2, 3 * num_frames, "mean"
    return num_frames, num_frames, "first"


def infraction_names(flags):
    return [name for name, on in zip(INFRACTION_TYPES, flags) if on]


@torch.no_grad()
def predict_video(model, video, num_frames, stride, max_windows, state_value_aggregation="first"):
    """Predicts windows of `num_frames` frames taken every `stride` frames and aggregates them.

    Distance is summed and penalty multiplied over the non-overlapping windows (every num_frames / stride-th
    window); infractions are the union over all windows; the state value is the mean over all windows or the
    value of the first one.
    """
    windows = video.unfold(0, num_frames, stride).permute(0, 4, 1, 2, 3)  # (W, T, H, W, 3)
    outputs = [model(chunk) for chunk in windows.split(max_windows)]
    distance, penalty, state_value, logits = (torch.cat(o).float().cpu() for o in zip(*outputs))

    distance = (distance.squeeze(1) * DISTANCE_SCALE).tolist()
    penalty = penalty.squeeze(1).tolist()
    state_value = state_value.squeeze(1).tolist()
    infractions = (torch.sigmoid(logits) > 0.5).tolist()

    step = num_frames // stride
    return {
        "distance_covered": sum(distance[::step]),
        "infraction_penalty": math.prod(penalty[::step]),
        "state_value": statistics.mean(state_value) if state_value_aggregation == "mean" else state_value[0],
        "infractions": infraction_names(map(any, zip(*infractions))),
        "windows": [
            {
                "start_frame": i * stride,
                "distance_covered": d,
                "infraction_penalty": p,
                "state_value": s,
                "infractions": infraction_names(f),
            }
            for i, (d, p, s, f) in enumerate(zip(distance, penalty, state_value, infractions))
        ],
    }


def main():
    args = parse_args()
    stride, min_frames, state_value_aggregation = protocol_settings(args.protocol, args.num_frames)
    dataset = InferenceDataset(args.video_dir, args.num_frames, stride, min_frames)
    loader = DataLoader(dataset, batch_size=None, num_workers=args.num_workers)
    logging.info(f"Found {len(dataset)} videos in {args.video_dir}")

    model = RelacsModel(build_tokenizer(args.tokenizer_dir, args.device), args.num_frames)
    load_checkpoint(model, args.checkpoint)
    model.to(args.device).eval()

    predictions, times = {}, []
    for video, num_frames, name in loader:
        video = video.to(args.device)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        predictions[name] = predict_video(
            model, video, args.num_frames, stride, args.max_windows, state_value_aggregation
        )
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        predictions[name]["num_frames"] = num_frames

    with open(args.output, "w") as f:
        json.dump(predictions, f, indent=4)
    logging.info(f"Saved {len(predictions)} predictions to {args.output}")
    if times:
        std = statistics.stdev(times) if len(times) > 1 else 0.0
        logging.info(f"Inference time per video: {statistics.mean(times):.4f} +- {std:.4f} s")


if __name__ == "__main__":
    main()
