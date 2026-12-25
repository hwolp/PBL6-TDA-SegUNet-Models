from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import threshold_yen
from tqdm import tqdm


MODALITIES = ("flair", "t1ce", "t1", "t2")


@dataclass(frozen=True)
class BraTSCase:
    case_id: str
    directory: Path

    def path_for(self, modality: str) -> Path:
        return self.directory / f"{self.case_id}_{modality}.nii"

    @property
    def seg_path(self) -> Path:
        return self.directory / f"{self.case_id}_seg.nii"


def discover_cases(raw_root: str | Path) -> list[BraTSCase]:
    """Find BraTS case folders below either the dataset root or nested root."""
    root = Path(raw_root).expanduser().resolve()
    cases: list[BraTSCase] = []
    for flair in sorted(root.rglob("*_flair.nii")):
        case_id = flair.name[: -len("_flair.nii")]
        directory = flair.parent
        if all((directory / f"{case_id}_{modality}.nii").is_file() for modality in MODALITIES) and (directory / f"{case_id}_seg.nii").is_file():
            cases.append(BraTSCase(case_id=case_id, directory=directory))
    unique = {case.case_id: case for case in cases}
    return [unique[key] for key in sorted(unique)]


def load_nifti(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32), dtype=np.float32)


def zscore_volume(volume: np.ndarray) -> np.ndarray:
    """Z-score each modality over non-zero brain voxels and keep background at zero."""
    volume = np.asarray(volume, dtype=np.float32)
    brain = np.abs(volume) > 1e-6
    if not np.any(brain):
        return np.zeros_like(volume, dtype=np.float32)
    values = volume[brain]
    mean = float(values.mean())
    std = float(values.std())
    if not math.isfinite(std) or std < 1e-6:
        std = 1.0
    result = (volume - mean) / std
    result[~brain] = 0.0
    return result.astype(np.float32, copy=False)


def _largest_component_centroid(mask: np.ndarray, min_size: int = 20) -> tuple[float, float] | None:
    labeled, count = ndi.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return None
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    component_id = int(np.argmax(sizes))
    if sizes[component_id] < min_size:
        return None
    ys, xs = np.where(labeled == component_id)
    return float(xs.mean()), float(ys.mean())


def automatic_flair_center(flair_slice: np.ndarray, min_component_size: int = 20) -> tuple[float, float]:
    """Estimate a tumor ROI center from FLAIR without using the segmentation label.

    This is the 2D adaptation of the report's Gaussian/edge/threshold/CCA flow.
    It is intentionally conservative: if no stable component is found, the center
    of the non-zero brain region (or image center) is used.
    """
    image = np.asarray(flair_slice, dtype=np.float32)
    brain = np.abs(image) > 1e-6
    if not np.any(brain):
        return (image.shape[1] / 2.0, image.shape[0] / 2.0)

    blurred = ndi.gaussian_filter(image, sigma=1.0)
    gx = ndi.sobel(blurred, axis=1, mode="nearest")
    gy = ndi.sobel(blurred, axis=0, mode="nearest")
    enhanced = blurred + 0.15 * np.hypot(gx, gy)
    values = enhanced[brain]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            threshold = float(threshold_yen(values))
    except (ValueError, RuntimeError):
        threshold = float(np.percentile(values, 90.0))
    roi = (enhanced >= threshold) & brain
    roi = ndi.binary_opening(roi, structure=np.ones((3, 3), dtype=bool), iterations=1)
    roi = ndi.binary_closing(roi, structure=np.ones((5, 5), dtype=bool), iterations=1)
    roi = ndi.binary_fill_holes(roi)
    center = _largest_component_centroid(roi, min_size=min_component_size)
    if center is not None:
        return center

    ys, xs = np.where(brain)
    return float(xs.mean()), float(ys.mean())


def ground_truth_center(seg_slice: np.ndarray) -> tuple[float, float] | None:
    """Get the centroid of the largest labeled tumor component (oracle/debug mode)."""
    return _largest_component_centroid(np.asarray(seg_slice) > 0, min_size=1)


def crop_centered(array: np.ndarray, center_xy: tuple[float, float], patch_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop a fixed patch and return (patch, top-left x/y) with safe clamping."""
    height, width = array.shape[:2]
    if patch_size > height or patch_size > width:
        raise ValueError(f"patch_size={patch_size} exceeds slice size {(height, width)}")
    cx, cy = center_xy
    x0 = int(round(cx - patch_size / 2.0))
    y0 = int(round(cy - patch_size / 2.0))
    x0 = min(max(x0, 0), width - patch_size)
    y0 = min(max(y0, 0), height - patch_size)
    return array[y0 : y0 + patch_size, x0 : x0 + patch_size], (x0, y0)


def _split_cases(cases: list[BraTSCase], seed: int, train_ratio: float, val_ratio: float) -> dict[str, list[BraTSCase]]:
    rng = np.random.default_rng(seed)
    shuffled = list(np.asarray(cases, dtype=object)[rng.permutation(len(cases))])
    n_train = int(round(len(shuffled) * train_ratio))
    n_val = int(round(len(shuffled) * val_ratio))
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def _prepare_one_case(
    case: BraTSCase,
    output_path: Path,
    patch_size: int,
    center_mode: str,
    min_component_size: int,
) -> list[dict]:
    volumes = [zscore_volume(load_nifti(case.path_for(modality))) for modality in MODALITIES]
    seg = load_nifti(case.seg_path).astype(np.uint8)
    shape = volumes[0].shape
    if shape != (240, 240, 155):
        raise ValueError(f"{case.case_id}: expected (240,240,155), found {shape}")
    if seg.shape != shape:
        raise ValueError(f"{case.case_id}: segmentation shape {seg.shape} != MRI shape {shape}")

    z_count = shape[2]
    images = np.empty((z_count, len(MODALITIES), patch_size, patch_size), dtype=np.float16)
    labels = np.empty((z_count, patch_size, patch_size), dtype=np.uint8)
    coords = np.empty((z_count, 4), dtype=np.int16)
    centers = np.empty((z_count, 2), dtype=np.float32)
    rows: list[dict] = []

    for z in range(z_count):
        flair_slice = volumes[0][:, :, z]
        seg_slice = seg[:, :, z]
        center = ground_truth_center(seg_slice) if center_mode == "gt" else None
        if center is None:
            center = automatic_flair_center(flair_slice, min_component_size=min_component_size)

        patch_coords: tuple[int, int] | None = None
        for channel, volume in enumerate(volumes):
            patch, current_coords = crop_centered(volume[:, :, z], center, patch_size)
            if patch_coords is None:
                patch_coords = current_coords
            images[z, channel] = patch.astype(np.float16, copy=False)
        label_patch, current_coords = crop_centered(seg_slice, center, patch_size)
        if patch_coords != current_coords:
            raise RuntimeError("Image and label crops do not share coordinates")
        labels[z] = label_patch
        coords[z] = (current_coords[0], current_coords[1], current_coords[0] + patch_size, current_coords[1] + patch_size)
        centers[z] = center
        rows.append(
            {
                "case_id": case.case_id,
                "z": z,
                "has_tumor": int(np.any(label_patch > 0)),
                "file": str(output_path.name),
                "x0": int(current_coords[0]),
                "y0": int(current_coords[1]),
                "center_x": float(center[0]),
                "center_y": float(center[1]),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        images=images,
        seg=labels,
        coords=coords,
        centers=centers,
        case_id=np.asarray(case.case_id),
    )
    return rows


def prepare_dataset(
    raw_root: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    patch_size: int = 128,
    center_mode: str = "auto",
    min_component_size: int = 20,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    limit_cases: int | None = None,
) -> pd.DataFrame:
    cases = discover_cases(raw_root)
    if not cases:
        raise FileNotFoundError(f"No complete BraTS cases found below {raw_root}")
    raw_root_path = Path(raw_root).expanduser().resolve()
    skipped_missing_seg = []
    for flair in sorted(raw_root_path.rglob("*_flair.nii")):
        case_id = flair.name[: -len("_flair.nii")]
        directory = flair.parent
        has_modalities = all((directory / f"{case_id}_{modality}.nii").is_file() for modality in MODALITIES)
        has_seg = (directory / f"{case_id}_seg.nii").is_file()
        if has_modalities and not has_seg:
            skipped_missing_seg.append(case_id)
    if limit_cases is not None:
        cases = cases[:limit_cases]
    splits = _split_cases(cases, seed, train_ratio, val_ratio)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for split, split_cases in splits.items():
        for case in tqdm(split_cases, desc=f"Preparing {split}", unit="case"):
            case_output = output / "cases" / f"{case.case_id}.npz"
            rows = _prepare_one_case(
                case=case,
                output_path=case_output,
                patch_size=patch_size,
                center_mode=center_mode,
                min_component_size=min_component_size,
            )
            for row in rows:
                row["split"] = split
            all_rows.extend(rows)

    manifest = pd.DataFrame(all_rows).sort_values(["split", "case_id", "z"]).reset_index(drop=True)
    manifest.to_csv(output / "manifest.csv", index=False)
    summary = {
        "raw_root": str(raw_root_path),
        "output_dir": str(output),
        "seed": seed,
        "patch_size": patch_size,
        "center_mode": center_mode,
        "case_count": len(cases),
        "skipped_missing_seg": sorted(set(skipped_missing_seg)),
        "slice_count": len(manifest),
        "split_cases": {key: len(value) for key, value in splits.items()},
        "split_slices": {key: int((manifest["split"] == key).sum()) for key in splits},
        "tumor_slices": {key: int(((manifest["split"] == key) & (manifest["has_tumor"] == 1)).sum()) for key in splits},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest
