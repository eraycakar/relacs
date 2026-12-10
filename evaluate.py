import argparse
import json

import numpy as np
from scipy.stats import kendalltau, spearmanr

from src.labels import INFRACTION_TYPES

REGRESSION_KEYS = ["distance_covered", "infraction_penalty", "state_value"]
# Ground-truth state value intervals: [0, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8), [0.8, 1.0), {1.0}
STATE_VALUE_EDGES = [0.2, 0.4, 0.6, 0.8]
STATE_VALUE_BINS = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0", "1.0"]


def state_value_bins(values, eps=1e-6):
    values = np.asarray(values, dtype=float)
    return np.where(values >= 1.0 - eps, len(STATE_VALUE_BINS) - 1, np.digitize(values, STATE_VALUE_EDGES))


def binned_metrics(pred, gt):
    """Rank correlation between predictions and ground-truth state value intervals, and per-interval statistics."""
    pred, bins = np.asarray(pred, dtype=float), state_value_bins(gt)
    per_bin = {
        name: {"count": int((bins == i).sum()), "mean": float(pred[bins == i].mean()), "std": float(pred[bins == i].std())}
        for i, name in enumerate(STATE_VALUE_BINS)
        if (bins == i).any()
    }
    return {
        "per_bin": per_bin,
        "kendall_tau": float(kendalltau(pred, bins)[0]),
        "spearman_rho": float(spearmanr(pred, bins)[0]),
    }


def regression_metrics(pred, gt):
    pred, gt = np.asarray(pred, dtype=float), np.asarray(gt, dtype=float)
    return {
        "mae": float(np.abs(pred - gt).mean()),
        "kendall_tau": float(kendalltau(pred, gt)[0]),
        "spearman_rho": float(spearmanr(pred, gt)[0]),
    }


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": int(tp + fn)}


def infraction_metrics(pred_sets, gt_sets):
    pred = np.array([[name in s for name in INFRACTION_TYPES] for s in pred_sets])
    gt = np.array([[name in s for name in INFRACTION_TYPES] for s in gt_sets])
    tp, fp, fn = (pred & gt).sum(0), (pred & ~gt).sum(0), (~pred & gt).sum(0)

    per_class = {name: precision_recall_f1(tp[i], fp[i], fn[i]) for i, name in enumerate(INFRACTION_TYPES)}
    return {
        "per_class": per_class,
        "macro_f1": float(np.mean([m["f1"] for m in per_class.values()])),
        "micro_f1": precision_recall_f1(tp.sum(), fp.sum(), fn.sum())["f1"],
    }


def evaluate(predictions, annotations):
    names = sorted(annotations)
    missing = [n for n in names if n not in predictions]
    if missing:
        raise KeyError(f"{len(missing)} annotated videos have no prediction, e.g. {missing[:5]}")

    results = {
        key: regression_metrics([predictions[n][key] for n in names], [annotations[n][key] for n in names])
        for key in REGRESSION_KEYS
    }
    results["state_value_binned"] = binned_metrics(
        [predictions[n]["state_value"] for n in names], [annotations[n]["state_value"] for n in names]
    )
    results["infractions"] = infraction_metrics(
        [set(predictions[n]["infractions"]) for n in names], [set(annotations[n]["infractions"]) for n in names]
    )
    results["num_videos"] = len(names)
    return results


def print_results(results):
    print(f"Evaluated {results['num_videos']} videos\n")
    print(f"{'target':<20}{'MAE':>10}{'Kendall tau':>14}{'Spearman rho':>14}")
    for key in REGRESSION_KEYS:
        m = results[key]
        print(f"{key:<20}{m['mae']:>10.4f}{m['kendall_tau']:>14.4f}{m['spearman_rho']:>14.4f}")

    binned = results["state_value_binned"]
    print(f"\n{'GT state value':<20}{'count':>8}{'mean pred':>12}{'std':>8}")
    for name, m in binned["per_bin"].items():
        print(f"{name:<20}{m['count']:>8}{m['mean']:>12.3f}{m['std']:>8.3f}")
    print(f"vs. GT intervals: Kendall tau {binned['kendall_tau']:.4f}   Spearman rho {binned['spearman_rho']:.4f}")

    inf = results["infractions"]
    print(f"\n{'infraction':<34}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}")
    for name, m in inf["per_class"].items():
        print(f"{name:<34}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{m['support']:>9}")
    print(f"\nmacro-F1: {inf['macro_f1']:.4f}   micro-F1: {inf['micro_f1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate RELACS predictions")
    parser.add_argument("--predictions", default="predictions.json")
    parser.add_argument("--annotations", default="data/COCA/test.json")
    parser.add_argument("--output", default=None, help="save metrics as JSON")
    args = parser.parse_args()

    with open(args.predictions) as f:
        predictions = json.load(f)
    with open(args.annotations) as f:
        annotations = json.load(f)

    results = evaluate(predictions, annotations)
    print_results(results)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
