from __future__ import annotations

import json
import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tda_seg_unet.tda import make_tda_channels


SOURCE = ROOT / "prepared_brats2d"


def choose_indices(group: pd.DataFrame, k: int) -> np.ndarray:
    tumor = group[group["has_tumor"] > 0].sort_values("z")
    if tumor.empty:
        return np.empty(0, dtype=np.int64)
    if len(tumor) <= k:
        return tumor["z"].to_numpy(dtype=np.int64)
    positions = np.linspace(0, len(tumor) - 1, k).round().astype(int)
    return tumor.iloc[np.unique(positions)]["z"].to_numpy(dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a reduced BraTS 2D dataset with precomputed TDA cache.")
    parser.add_argument("--slices", type=int, default=10, help="Maximum tumor-containing slices per case.")
    parser.add_argument("--output", type=Path, default=None, help="Output directory; defaults to Demo2/prepared_brats2d_<slices>slices.")
    parser.add_argument("--overwrite", action="store_true", help="Allow regenerating an existing output directory.")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker threads per case (defaults to 8).")
    args = parser.parse_args()
    if args.slices <= 0:
        raise ValueError("--slices must be a positive integer")

    slices_per_case = args.slices
    workers_per_case = max(1, args.workers)
    output = args.output or (Path(__file__).resolve().parent / f"prepared_brats2d_{slices_per_case}slices")
    manifest_path = SOURCE / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing source manifest: {manifest_path}")

    manifest = pd.read_csv(manifest_path)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists; use --overwrite to regenerate: {output}")
    if output.exists():
        print(f"Output exists; regenerating files in: {output}")
    (output / "cases").mkdir(parents=True, exist_ok=True)
    (output / "tda_cache").mkdir(parents=True, exist_ok=True)

    selected_rows: list[dict] = []
    case_count = 0
    tda_count = 0

    for case_file, group in tqdm(manifest.groupby("file", sort=True), desc=f"Demo2 {slices_per_case}-slice cases", unit="case"):
        indices = choose_indices(group, slices_per_case)
        if len(indices) == 0:
            continue
        source_path = SOURCE / "cases" / case_file
        with np.load(source_path, allow_pickle=False) as source:
            images = np.asarray(source["images"])[indices]
            seg = np.asarray(source["seg"])[indices]
            case_id = source["case_id"]
        np.savez_compressed(output / "cases" / case_file, images=images, seg=seg, case_id=case_id)

        tda = np.empty((len(indices), 4, 128, 128), dtype=np.float16)

        def compute_tda(new_z: int) -> np.ndarray:
            return make_tda_channels(
                images[new_z, 0].astype(np.float32),
                images[new_z, 1].astype(np.float32),
                output_size=128,
                grid_size=32,
                tda_input_size=64,
            ).astype(np.float16)

        # TDA của các lát trong cùng một bệnh nhân độc lập, chạy song song để rút ngắn thời gian.
        workers = min(workers_per_case, len(indices))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for new_z, tda_slice in enumerate(executor.map(compute_tda, range(len(indices)))):
                tda[new_z] = tda_slice
        np.savez_compressed(output / "tda_cache" / case_file, tda=tda, case_id=case_id)

        split = str(group["split"].iloc[0])
        for new_z, source_z in enumerate(indices.tolist()):
            selected_rows.append(
                {
                    "file": case_file,
                    "z": new_z,
                    "source_z": source_z,
                    "split": split,
                    "has_tumor": 1,
                }
            )
        case_count += 1
        tda_count += len(indices)

    out_manifest = pd.DataFrame(selected_rows)
    out_manifest.to_csv(output / "manifest.csv", index=False)
    summary = {
        "source": str(SOURCE),
        "slices_per_case_max": slices_per_case,
        "cases": case_count,
        "slices": len(out_manifest),
        "tda_channels": ["flair_h0", "flair_h1", "t1ce_h0", "t1ce_h1"],
        "tda_cache_slices": tda_count,
        "splits": out_manifest.groupby("split").size().to_dict(),
        "note": f"Up to {slices_per_case} tumor-containing axial slices selected evenly per case; this is a fast demo subset, not the full-paper protocol.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
