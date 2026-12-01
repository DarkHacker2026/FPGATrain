# SPDX-License-Identifier: Apache-2.0
"""MNIST dataset loader and fixed-point image quantization."""

from __future__ import annotations

import gzip
import hashlib
import os
import struct
from pathlib import Path

import numpy as np

from fpgatrain.quant.fixed_point import FixedPointConfig, quantize


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic {magic} in {path}")
        buf = f.read(count * rows * cols)
    return np.frombuffer(buf, dtype=np.uint8).reshape(count, rows * cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic {magic} in {path}")
        buf = f.read(count)
    return np.frombuffer(buf, dtype=np.uint8)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mnist_splits(
    *,
    data_dir: str | Path | None = None,
    train_samples: int = 10000,
    val_samples: int = 2000,
    test_samples: int = 10000,
    seed: int = 20261128,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    dict[str, str],
]:
    """Load deterministic MNIST train/validation/test uint8 arrays and file checksums."""
    env_dir = os.environ.get("FPGATRAIN_DATA_DIR") if "os" in globals() else None
    root = (
        Path(data_dir)
        if data_dir is not None
        else (Path(env_dir) if env_dir else Path.home() / ".cache" / "fpgatrain" / "mnist")
    )
    raw_dir = root / "MNIST" / "raw"
    files = {
        "train_images": raw_dir / "train-images-idx3-ubyte.gz",
        "train_labels": raw_dir / "train-labels-idx1-ubyte.gz",
        "test_images": raw_dir / "t10k-images-idx3-ubyte.gz",
        "test_labels": raw_dir / "t10k-labels-idx1-ubyte.gz",
    }
    missing = [p for p in files.values() if not p.exists()]
    if missing:
        try:
            import torchvision

            torchvision.datasets.MNIST(root=str(root), train=True, download=True)
            torchvision.datasets.MNIST(root=str(root), train=False, download=True)
        except Exception as exc:  # pragma: no cover - network/optional dep
            raise FileNotFoundError(
                f"MNIST raw IDX files missing under {raw_dir}: {missing}"
            ) from exc

    checksums = {name: _sha256_file(p) for name, p in files.items()}
    x_tr_all = _read_idx_images(files["train_images"])
    y_tr_all = _read_idx_labels(files["train_labels"])
    x_te_all = _read_idx_images(files["test_images"])
    y_te_all = _read_idx_labels(files["test_labels"])

    if train_samples + val_samples > len(x_tr_all):
        raise ValueError("train_samples + val_samples exceeds 60,000 MNIST training samples")
    if test_samples > len(x_te_all):
        raise ValueError("test_samples exceeds 10,000 MNIST test samples")

    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(len(x_tr_all))
    tr_idx = perm[:train_samples]
    va_idx = perm[train_samples : train_samples + val_samples]

    return (
        (x_tr_all[tr_idx], y_tr_all[tr_idx]),
        (x_tr_all[va_idx], y_tr_all[va_idx]),
        (x_te_all[:test_samples], y_te_all[:test_samples]),
        checksums,
    )


def quantize_uint8_dataset(
    images: np.ndarray,
    config: FixedPointConfig,
) -> list[list[int]]:
    """Quantize uint8 [0..255] image rows into fixed-point ``(act_width, act_frac)`` ints."""
    lut = [
        quantize(
            px / 255.0,
            config.act_width,
            config.act_frac,
            rounding="nearest",
            saturation=True,
            allow_float=True,
        )
        for px in range(256)
    ]
    return [[lut[int(px)] for px in row] for row in images]

