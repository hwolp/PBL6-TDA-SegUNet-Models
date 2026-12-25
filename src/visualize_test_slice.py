"""Create a visual demo of one test slice and the best.pt prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate_30slices import (
    DEFAULT_CHECKPOINTS,
    DEFAULT_DATA_DIR,
    TDASegUNet,
    find_checkpoint,
    load_checkpoint,
    to_class_mask,
)


ROOT = Path(__file__).resolve().parent


def normalize_for_display(image: np.ndarray) -> np.ndarray:
    low, high = np.percentile(image, [1, 99])
    return np.clip((image - low) / max(high - low, 1e-8), 0, 1)


def color_mask_overlay(base: np.ndarray, mask: np.ndarray, raw_labels: bool) -> np.ndarray:
    result = np.repeat(normalize_for_display(base)[..., None], 3, axis=2) * 0.58
    colors = {
        1: np.array([0.95, 0.20, 0.15]),  # NCR/NET
        2: np.array([0.20, 0.85, 0.25]),  # edema
        3 if not raw_labels else 4: np.array([0.20, 0.45, 1.00]),  # ET
    }
    for label, color in colors.items():
        result[mask == label] = 0.28 * result[mask == label] + 0.72 * color
    return np.clip(result, 0, 1)


def wt_error_image(base: np.ndarray, truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    result = np.repeat(normalize_for_display(base)[..., None], 3, axis=2) * 0.58
    truth_wt = truth > 0
    pred_wt = prediction > 0
    tp = truth_wt & pred_wt
    fn = truth_wt & ~pred_wt
    fp = ~truth_wt & pred_wt
    result[tp] = 0.25 * result[tp] + 0.75 * np.array([0.20, 0.85, 0.25])
    result[fn] = 0.25 * result[fn] + 0.75 * np.array([0.95, 0.20, 0.15])
    result[fp] = 0.25 * result[fp] + 0.75 * np.array([0.20, 0.45, 1.00])
    return np.clip(result, 0, 1)


def choose_slice(data_dir: Path, manifest: pd.DataFrame, requested_case: str | None, requested_z: int | None) -> tuple[str, int]:
    test = manifest[manifest["split"].eq("test")]
    if requested_case is not None:
        rows = test[test["file"].eq(requested_case)]
        if rows.empty:
            raise ValueError(f"Không tìm thấy case test: {requested_case}")
        z = int(rows.iloc[0].z if requested_z is None else requested_z)
        if z not in rows.z.astype(int).tolist():
            raise ValueError(f"z={z} không nằm trong test case {requested_case}")
        return requested_case, z

    best = None
    for file_name, rows in test.groupby("file", sort=True):
        with np.load(data_dir / "cases" / file_name, allow_pickle=False) as case:
            for z in rows.z.astype(int):
                area = int(np.count_nonzero(case["seg"][z]))
                if best is None or area > best[0]:
                    best = (area, str(file_name), int(z))
    if best is None:
        raise ValueError("Test split không có lát cắt.")
    return best[1], best[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize one best.pt prediction on a test slice.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--case", type=str, default=None, help="Ví dụ: BraTS20_Training_007.npz")
    parser.add_argument("--z", type=int, default=None, help="Index z trong file case.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluation_30slices")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    data_dir = args.data.resolve()
    manifest = pd.read_csv(data_dir / "manifest.csv")
    case_name, z = choose_slice(data_dir, manifest, args.case, args.z)
    case_path = data_dir / "cases" / case_name
    tda_path = data_dir / "tda_cache" / case_name
    with np.load(case_path, allow_pickle=False) as case, np.load(tda_path, allow_pickle=False) as tda_case:
        flair = case["images"][z, 0].astype(np.float32)
        truth_raw = case["seg"][z].astype(np.uint8)
        tda = tda_case["tda"][z].astype(np.float32)
        x = np.concatenate([case["images"][z, :2].astype(np.float32), tda], axis=0)[None]

    truth = to_class_mask(truth_raw)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint_path = find_checkpoint(args.checkpoint)
    model = TDASegUNet().to(device)
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    model.eval()
    with torch.inference_mode():
        prediction = model(torch.from_numpy(x).to(device)).argmax(1).cpu().numpy()[0]

    regions = {
        "WT": (truth > 0, prediction > 0),
        "TC": (np.isin(truth, [1, 3]), np.isin(prediction, [1, 3])),
        "ET": (truth == 3, prediction == 3),
    }
    scores = {}
    for name, (truth_mask, pred_mask) in regions.items():
        denom = truth_mask.sum() + pred_mask.sum()
        scores[name] = float(2 * (truth_mask & pred_mask).sum() / denom) if denom else 1.0

    figure, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=180)
    axes[0].imshow(normalize_for_display(flair), cmap="gray")
    axes[0].set_title(f"FLAIR\n{case_name}, z={z}")
    axes[1].imshow(color_mask_overlay(flair, truth_raw, raw_labels=True))
    axes[1].set_title("Ground truth mask")
    axes[2].imshow(color_mask_overlay(flair, prediction, raw_labels=False))
    axes[2].set_title(f"Prediction\nWT {scores['WT']:.3f} | TC {scores['TC']:.3f} | ET {scores['ET']:.3f}")
    axes[3].imshow(wt_error_image(flair, truth, prediction))
    axes[3].set_title("WT error\nGreen TP | Red FN | Blue FP")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(f"TDA-SegUNet test-slice demo — checkpoint epoch {checkpoint.get('epoch', 'n/a')}", fontsize=14, fontweight="bold")
    figure.tight_layout()
    args.output.mkdir(parents=True, exist_ok=True)
    output_path = args.output / f"demo_{Path(case_name).stem}_z{z}.png"
    figure.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Case: {case_name}, z={z}, source_z={int(manifest[(manifest.file == case_name) & (manifest.z == z)].source_z.iloc[0])}")
    print(f"Dice: WT={scores['WT']:.4f}, TC={scores['TC']:.4f}, ET={scores['ET']:.4f}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
