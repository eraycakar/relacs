# Training

```bash
bash scripts/train.sh data/COCA checkpoints
```

This trains on all visible GPUs with the default settings: 16-frame segments, 50 epochs, Adam with learning rate 1e-4, and batch size 8 videos per GPU. You can also call `train.py` directly:

```bash
# single GPU
python train.py --video_dir data/COCA/train --train_annotation data/COCA/train.json --save_dir checkpoints

# multiple GPUs
torchrun --standalone --nproc_per_node=4 train.py --video_dir data/COCA/train --train_annotation data/COCA/train.json --save_dir checkpoints
```

## Sampling

Each epoch samples one window from every training video. The window is centred on an infraction if the video contains one, and sampled uniformly otherwise. `--sampling` selects what is taken from the window:

- `segments` (default, as in the paper): a 48-frame window split into 5 overlapping 16-frame segments with a stride of 8 frames. A batch of 8 videos thus gives 40 segments.
- `clip`: a single 16-frame clip.

Videos shorter than the window are padded by repeating their last frame.

## Loss

The loss is `0.5 L1(distance) + 0.5 L1(penalty) + L1(state value) + 0.5 BCE(infractions)`.

## Checkpoints

A checkpoint is saved as `checkpoints/epoch_<i>.pth` every `--save_every` epochs (default 10) and after the last epoch. Use `--resume checkpoints/epoch_<i>.pth` to continue training from one. See `python train.py -h` for all options.
