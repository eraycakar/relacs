import argparse
import os
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from loguru import logger as logging
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.data import TrainDataset
from src.labels import TARGET_DISTANCE, TARGET_INFRACTIONS, TARGET_PENALTY, TARGET_STATE_VALUE
from src.model import TOKENIZER_NAME, RelacsModel, build_tokenizer, load_checkpoint

LOSS_WEIGHTS = {"distance": 0.5, "penalty": 0.5, "state_value": 1.0, "infractions": 0.5}
SAMPLING_SEGMENTS = {"segments": 5, "clip": 1}


def parse_args():
    parser = argparse.ArgumentParser(description="Train RELACS")
    parser.add_argument("--train_annotation", default="data/COCA/train.json")
    parser.add_argument("--video_dir", default="data/COCA/train")
    parser.add_argument("--tokenizer_dir", default=f"pretrained_ckpts/{TOKENIZER_NAME}")
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--num_frames", type=int, default=16, help="frames per clip (multiple of 8)")
    parser.add_argument(
        "--sampling",
        choices=list(SAMPLING_SEGMENTS),
        default="segments",
        help="segments: 5 overlapping clips (stride num_frames/2) per video, as in the paper; "
        "clip: a single clip per video",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8, help="videos per GPU (each gives --sampling segments)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def setup_distributed():
    if "LOCAL_RANK" not in os.environ:
        return 0, 1, "cuda" if torch.cuda.is_available() else "cpu"
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), f"cuda:{local_rank}"


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def compute_losses(outputs, targets):
    distance, penalty, state_value, infractions = outputs
    return {
        "distance": F.l1_loss(distance.squeeze(1), targets[:, TARGET_DISTANCE]),
        "penalty": F.l1_loss(penalty.squeeze(1), targets[:, TARGET_PENALTY]),
        "state_value": F.l1_loss(state_value.squeeze(1), targets[:, TARGET_STATE_VALUE]),
        "infractions": F.binary_cross_entropy_with_logits(infractions, targets[:, TARGET_INFRACTIONS]),
    }


def main():
    args = parse_args()
    rank, world_size, device = setup_distributed()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
        logging.info(vars(args))

    dataset = TrainDataset(args.train_annotation, args.video_dir, args.num_frames, SAMPLING_SEGMENTS[args.sampling])
    sampler = DistributedSampler(dataset) if world_size > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker,
    )

    model = RelacsModel(build_tokenizer(args.tokenizer_dir, device), args.num_frames).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    if args.resume:
        checkpoint = load_checkpoint(model, args.resume, map_location=device)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1

    raw_model = model
    if world_size > 1:
        model = DDP(model, device_ids=[torch.cuda.current_device()], find_unused_parameters=True)

    model.train()
    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)

        loss_sums = torch.zeros(1 + len(LOSS_WEIGHTS), device=device)
        num_batches = 0
        for video, targets, _ in loader:
            # (B, S, T, H, W, 3) -> (B * S, T, H, W, 3): every segment is a separate sample
            video, targets = video.flatten(0, 1), targets.flatten(0, 1)
            losses = compute_losses(model(video.to(device, non_blocking=True)), targets.to(device))
            loss = sum(LOSS_WEIGHTS[k] * v for k, v in losses.items())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sums += torch.stack([loss.detach()] + [v.detach() for v in losses.values()])
            num_batches += 1

        if world_size > 1:
            dist.all_reduce(loss_sums)
        loss_means = (loss_sums / (num_batches * world_size)).tolist()

        if rank == 0:
            names = ["total"] + list(LOSS_WEIGHTS)
            logging.info(f"epoch {epoch} | " + " | ".join(f"{n}: {v:.4f}" for n, v in zip(names, loss_means)))

            if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
                path = os.path.join(args.save_dir, f"epoch_{epoch}.pth")
                torch.save(
                    {
                        "epoch": epoch,
                        "num_frames": args.num_frames,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    path,
                )
                logging.info(f"Saved {path}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
