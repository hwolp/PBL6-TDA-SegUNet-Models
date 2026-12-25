from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .tda import make_tda_channels


RAW_TO_CLASS = {0: 0, 1: 1, 2: 2, 4: 3}


class BraTSSliceDataset(Dataset):
    """Lazy dataset over 2D tumor-centered slices saved by prepare_2d.py."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        use_tda: bool = False,
        augment: bool = False,
        cache_cases: int = 2,
        tda_cache_dir: str | Path | None = None,
        tda_grid_size: int = 32,
        tda_input_size: int = 64,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.data_root = self.manifest_path.parent
        all_rows = pd.read_csv(self.manifest_path)
        self.rows = all_rows[all_rows["split"] == split].reset_index(drop=True)
        self.use_tda = use_tda
        self.augment = augment
        self.cache_cases = max(1, cache_cases)
        self.tda_cache_dir = Path(tda_cache_dir).resolve() if tda_cache_dir else None
        self.tda_grid_size = tda_grid_size
        self.tda_input_size = tda_input_size
        self._cache: OrderedDict[str, np.lib.npyio.NpzFile] = OrderedDict()
        self._tda_cache: OrderedDict[str, np.lib.npyio.NpzFile] = OrderedDict()
        if self.rows.empty:
            raise ValueError(f"No rows for split={split} in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _load_case(self, name: str) -> np.lib.npyio.NpzFile:
        if name in self._cache:
            item = self._cache.pop(name)
            self._cache[name] = item
            return item
        path = self.data_root / "cases" / name
        item = np.load(path, allow_pickle=False)
        self._cache[name] = item
        while len(self._cache) > self.cache_cases:
            _, old = self._cache.popitem(last=False)
            old.close()
        return item

    def _load_tda_case(self, name: str) -> np.lib.npyio.NpzFile:
        if self.tda_cache_dir is None:
            raise RuntimeError("tda_cache_dir is not configured")
        if name in self._tda_cache:
            item = self._tda_cache.pop(name)
            self._tda_cache[name] = item
            return item
        path = self.tda_cache_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing TDA cache: {path}. Run scripts/cache_tda.py first.")
        item = np.load(path, allow_pickle=False)
        self._tda_cache[name] = item
        while len(self._tda_cache) > self.cache_cases:
            _, old = self._tda_cache.popitem(last=False)
            old.close()
        return item

    @staticmethod
    def _augment(image: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])
            target = torch.flip(target, dims=[1])
        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[1])
            target = torch.flip(target, dims=[0])
        k = int(torch.randint(0, 4, ()).item())
        if k:
            image = torch.rot90(image, k, dims=[1, 2])
            target = torch.rot90(target, k, dims=[0, 1])
        return image, target

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows.iloc[index]
        case = self._load_case(str(row["file"]))
        z = int(row["z"])
        modalities = np.asarray(case["images"][z], dtype=np.float32)
        image = np.stack([modalities[0], modalities[1]], axis=0)
        if self.use_tda:
            if self.tda_cache_dir is not None:
                tda = np.asarray(self._load_tda_case(str(row["file"]))["tda"][z], dtype=np.float32)
            else:
                tda = make_tda_channels(
                    image[0],
                    image[1],
                    output_size=image.shape[-1],
                    grid_size=self.tda_grid_size,
                    tda_input_size=self.tda_input_size,
                )
            image = np.concatenate([image, tda], axis=0)

        raw_target = np.asarray(case["seg"][z], dtype=np.uint8)
        target = np.zeros_like(raw_target, dtype=np.int64)
        for raw_label, class_id in RAW_TO_CLASS.items():
            target[raw_target == raw_label] = class_id
        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).float()
        target_tensor = torch.from_numpy(np.ascontiguousarray(target)).long()
        if self.augment:
            image_tensor, target_tensor = self._augment(image_tensor, target_tensor)
        return image_tensor, target_tensor

    def tumor_sampling_weights(self, tumor_weight: float = 3.0) -> torch.Tensor:
        values = self.rows["has_tumor"].to_numpy(dtype=np.float32)
        return torch.from_numpy(np.where(values > 0, tumor_weight, 1.0).astype(np.float64))
