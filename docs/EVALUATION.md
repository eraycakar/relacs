# Evaluation

```bash
bash scripts/test.sh checkpoints/relacs.pth data/COCA predictions.json
```

This runs the two steps below:

```bash
python predict.py --checkpoint checkpoints/relacs.pth --video_dir data/COCA/test --output predictions.json
python evaluate.py --predictions predictions.json --annotations data/COCA/test.json
```

## Inference protocols

The model works on windows of `--num_frames` frames (default 16). Videos are padded at the end by repeating their last frame. `--protocol` selects how a video is split into windows and how the window predictions are combined:

| | `paper` (default) | `windows` |
|---|---|---|
| padding | to at least 48 frames, then so that the windows cover the video | to a multiple of 16 frames |
| windows | overlapping, stride 8 | non-overlapping |
| 25-frame test video | padded to 48 frames, 5 windows | padded to 32 frames, 2 windows |
| `distance_covered` | sum over non-overlapping windows | sum |
| `infraction_penalty` | product over non-overlapping windows | product |
| `state_value` | mean over all windows | first window |
| `infractions` | union | union |

`paper` follows the evaluation in the paper. For example:

```bash
bash scripts/test.sh checkpoints/relacs.pth data/COCA predictions.json windows
```

Per-window predictions, with their start frame, are also saved in `predictions.json` under `"windows"`.

## Metrics

`evaluate.py` reports:

- MAE, Kendall's τ and Spearman's ρ for `distance_covered`, `infraction_penalty` and `state_value`
- the evaluation in the appendix of the paper: test clips are grouped by their ground-truth state value into `[0.0, 0.2)`, `[0.2, 0.4)`, `[0.4, 0.6)`, `[0.6, 0.8)`, `[0.8, 1.0)` and `1.0`; it reports the mean and standard deviation of the predicted state value in each group, and Kendall's τ and Spearman's ρ between the predictions and the groups
- per-class precision, recall and F1, plus macro-F1 and micro-F1, for the six infraction types

Use `--output metrics.json` to save the metrics.
