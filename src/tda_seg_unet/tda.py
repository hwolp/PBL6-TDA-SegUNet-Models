from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom


def _persistence_points(image: np.ndarray, homology: int, min_persistence: float) -> np.ndarray:
    import gudhi

    filtration = np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    complex_ = gudhi.CubicalComplex(top_dimensional_cells=filtration)
    diagram = complex_.persistence(homology_coeff_field=2, min_persistence=min_persistence)
    points = [pair for dimension, pair in diagram if dimension == homology and np.isfinite(pair[1])]
    if not points:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def persistence_image(
    image: np.ndarray,
    homology: int,
    grid_size: int = 32,
    output_size: int = 128,
    bandwidth: float = 0.30,
    birth_range: tuple[float, float] = (-6.0, 6.0),
    persistence_range: tuple[float, float] = (0.0, 12.0),
    min_persistence: float = 0.05,
) -> np.ndarray:
    """Create a fixed-range persistence image from a 2D cubical filtration.

    The report uses H0/H1 persistence images as shape channels. The calculation
    is done on a 32x32 grid and bilinearly enlarged to 128x128 to keep CPU
    preprocessing practical while retaining the report's network input size.
    """
    points = _persistence_points(image, homology, min_persistence)
    if points.size == 0:
        return np.zeros((output_size, output_size), dtype=np.float32)

    births = points[:, 0]
    persistence = np.maximum(points[:, 1] - points[:, 0], 0.0)
    x = np.linspace(birth_range[0], birth_range[1], grid_size, dtype=np.float32)
    y = np.linspace(persistence_range[0], persistence_range[1], grid_size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    surface = np.zeros_like(xx, dtype=np.float32)
    scale = 2.0 * bandwidth * bandwidth
    for birth, life in zip(births, persistence):
        if birth < birth_range[0] or birth > birth_range[1] or life < persistence_range[0] or life > persistence_range[1]:
            continue
        surface += np.float32(life) * np.exp(-((xx - birth) ** 2 + (yy - life) ** 2) / scale)

    if output_size == grid_size:
        return surface.astype(np.float32, copy=False)
    factor = output_size / grid_size
    result = zoom(surface, (factor, factor), order=1)
    result = result[:output_size, :output_size]
    if result.shape != (output_size, output_size):
        padded = np.zeros((output_size, output_size), dtype=np.float32)
        padded[: result.shape[0], : result.shape[1]] = result
        result = padded
    return result.astype(np.float32, copy=False)


def make_tda_channels(
    flair_patch: np.ndarray,
    t1ce_patch: np.ndarray,
    output_size: int = 128,
    grid_size: int = 32,
    tda_input_size: int = 64,
    bandwidth: float = 0.30,
    min_persistence: float = 0.05,
) -> np.ndarray:
    """Return [FLAIR-H0, FLAIR-H1, T1ce-H0, T1ce-H1]."""
    if tda_input_size != flair_patch.shape[0]:
        factor = tda_input_size / flair_patch.shape[0]
        flair_patch = zoom(flair_patch, (factor, factor), order=1)
        t1ce_patch = zoom(t1ce_patch, (factor, factor), order=1)
    channels = []
    for patch in (flair_patch, t1ce_patch):
        channels.append(
            persistence_image(
                patch,
                homology=0,
                grid_size=grid_size,
                output_size=output_size,
                bandwidth=bandwidth,
                min_persistence=min_persistence,
            )
        )
        channels.append(
            persistence_image(
                patch,
                homology=1,
                grid_size=grid_size,
                output_size=output_size,
                bandwidth=bandwidth,
                min_persistence=min_persistence,
            )
        )
    return np.stack(channels, axis=0).astype(np.float32, copy=False)
