"""Standalone datasets for PoC 1 (zero torchvision or v1 dependency).

Provides:
- `make_smooth_sin_splits`: reproduces the exact `smooth_sin`, `datB_facil`,
  and `datB_dificil` regression tasks from v1.0-aistats.
- `load_mnist_splits`: pure-PyTorch MNIST IDX `.gz` reader that checks shared
  Mesogip / local data paths first and optionally downloads the 4 compact
  `.gz` files (~11.6 MB) into a cache/tmp directory if not already present.
- `make_disjoint_pairs`: splits a held-out validation tensor into `M` strictly
  disjoint mini-batch pairs for Theorem 3.1 U-statistic stopping.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import os
from pathlib import Path
import struct
import urllib.request

import torch
import torch.nn.functional as F


_MNIST_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)

_MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)


@dataclass(frozen=True)
class DatasetSplits:
    """In-memory train / validation / test tensor splits."""

    name: str
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor

    def to(self, device: torch.device) -> DatasetSplits:
        return DatasetSplits(
            name=self.name,
            train_x=self.train_x.to(device),
            train_y=self.train_y.to(device),
            val_x=self.val_x.to(device),
            val_y=self.val_y.to(device),
            test_x=self.test_x.to(device),
            test_y=self.test_y.to(device),
        )


def _generate_smooth_sin_tensor(
    *,
    nb_sample: int,
    batch_size: int,
    seed: int,
    in_features: int,
    out_features: int,
    active_features: int,
    frequency: float,
    phase_shift: float,
    interaction_strength: float,
    linear_strength: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to `SmoothSinDataLoader` generation without mutating global RNG."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    act_k = max(1, min(int(active_features), int(in_features)))
    feature_weights = torch.linspace(1.0, 2.0, act_k)

    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for _ in range(int(nb_sample)):
        x = torch.randn((int(batch_size), int(in_features)), generator=gen)
        y = torch.empty((int(batch_size), int(out_features)), dtype=x.dtype)
        active_x = x[:, :act_k]
        for d in range(int(out_features)):
            sinusoidal = torch.sin(
                frequency * feature_weights * active_x + phase_shift * d
            ).mean(dim=1)
            interaction = torch.sin(active_x[:, 0] * active_x[:, -1] + d)
            linear = active_x.mean(dim=1)
            y[:, d] = (
                sinusoidal
                + interaction_strength * interaction
                + linear_strength * linear
            )
        xs.append(x)
        ys.append(y)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def make_smooth_sin_splits(
    preset: str = "smooth_sin",
    *,
    train_batches: int = 16,
    val_batches: int = 16,
    test_batches: int = 128,
    batch_size: int = 64,
    train_seed: int = 0,
    val_seed: int = 2,
    test_seed: int = 1,
) -> DatasetSplits:
    """Create standard v1-compatible `smooth_sin`, `datB_facil`, or `datB_dificil` splits."""
    presets = {
        "smooth_sin": dict(
            in_features=4,
            out_features=1,
            active_features=3,
            frequency=1.5,
            phase_shift=0.5,
            interaction_strength=0.25,
            linear_strength=0.1,
        ),
        "datB_facil": dict(
            in_features=4,
            out_features=1,
            active_features=1,
            frequency=0.5,
            phase_shift=0.5,
            interaction_strength=0.0,
            linear_strength=0.1,
        ),
        "datB_dificil": dict(
            in_features=4,
            out_features=1,
            active_features=4,
            frequency=3.0,
            phase_shift=0.5,
            interaction_strength=0.6,
            linear_strength=0.1,
        ),
    }
    if preset not in presets:
        raise ValueError(f"Unknown smooth_sin preset {preset!r}; expected {sorted(presets)}")
    cfg = presets[preset]

    train_x, train_y = _generate_smooth_sin_tensor(
        nb_sample=train_batches, batch_size=batch_size, seed=train_seed, **cfg
    )
    val_x, val_y = _generate_smooth_sin_tensor(
        nb_sample=val_batches, batch_size=batch_size, seed=val_seed, **cfg
    )
    test_x, test_y = _generate_smooth_sin_tensor(
        nb_sample=test_batches, batch_size=batch_size, seed=test_seed, **cfg
    )
    return DatasetSplits(
        name=preset,
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
    )


def _mnist_candidate_dirs(data_dir: str | Path | None) -> list[Path]:
    candidates: list[Path] = []
    if data_dir is not None:
        root = Path(data_dir)
        candidates.extend([root, root / "raw", root / "mnist" / "raw", root / "MNIST" / "raw"])

    for env_key in ("SCALABLE_FGD_DATA_DIR", "MESOGIP_DATA_DIR"):
        env_val = os.environ.get(env_key)
        if env_val:
            p = Path(env_val)
            candidates.extend([p, p / "raw", p / "mnist" / "raw", p / "MNIST" / "raw"])

    candidates.extend(
        [
            Path("/home/ensta/data/mnist/raw"),
            Path("/home/ensta/data/MNIST/raw"),
            Path("/home/ensta/data/mnist"),
            Path("data/mnist/raw"),
            Path("data/MNIST/raw"),
            Path.home() / ".cache" / "scalable_fgd" / "mnist" / "raw",
        ]
    )
    return candidates


def _download_mnist_files(target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname in _MNIST_FILES:
        dest = target_dir / fname
        if dest.exists() and dest.stat().st_size > 0:
            continue
        last_err: Exception | None = None
        for mirror in _MNIST_MIRRORS:
            url = mirror + fname
            tmp_dest = target_dir / f".{fname}.part"
            try:
                urllib.request.urlretrieve(url, tmp_dest)
                tmp_dest.replace(dest)
                last_err = None
                break
            except Exception as exc:  # pragma: no cover - network dependent
                last_err = exc
                if tmp_dest.exists():
                    tmp_dest.unlink()
        if last_err is not None:
            raise RuntimeError(
                f"Failed to download MNIST file {fname} from all mirrors: {last_err}"
            ) from last_err
    return target_dir


def _read_idx_images(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid MNIST image magic in {path}: {magic}")
        raw = handle.read()
    arr = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return arr.reshape(count, 1, rows, cols).float() / 255.0


def _read_idx_labels(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid MNIST label magic in {path}: {magic}")
        raw = handle.read()
    arr = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
    return arr.reshape(count)


def load_mnist_splits(
    *,
    data_dir: str | Path | None = None,
    download: bool = True,
    train_samples: int = 10_000,
    val_samples: int = 2_000,
    test_samples: int = 2_000,
    flatten: bool = False,
    one_hot: bool = True,
    seed: int = 0,
) -> DatasetSplits:
    """Load MNIST splits without torchvision, searching cluster/local paths first."""
    candidates = _mnist_candidate_dirs(data_dir)
    root = next(
        (c for c in candidates if all((c / f).exists() for f in _MNIST_FILES)),
        None,
    )
    if root is None:
        if not download:
            searched = ", ".join(str(c) for c in candidates)
            raise FileNotFoundError(f"MNIST IDX .gz files not found in: {searched}")
        dl_root = (
            Path(data_dir) / "raw"
            if data_dir is not None
            else Path.home() / ".cache" / "scalable_fgd" / "mnist" / "raw"
        )
        root = _download_mnist_files(dl_root)

    train_imgs = _read_idx_images(root / "train-images-idx3-ubyte.gz")
    train_lbls = _read_idx_labels(root / "train-labels-idx1-ubyte.gz")
    test_imgs = _read_idx_images(root / "t10k-images-idx3-ubyte.gz")
    test_lbls = _read_idx_labels(root / "t10k-labels-idx1-ubyte.gz")

    # Global standardization (safe for both Conv2d border pixels and flat MLPs).
    mean = float(train_imgs.mean().item())
    std = max(float(train_imgs.std().item()), 1e-6)
    train_imgs = (train_imgs - mean) / std
    test_imgs = (test_imgs - mean) / std

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    train_perm = torch.randperm(train_imgs.shape[0], generator=gen)
    test_perm = torch.randperm(test_imgs.shape[0], generator=gen)

    if train_samples + val_samples > train_imgs.shape[0]:
        raise ValueError("train_samples + val_samples exceeds 60,000")
    if test_samples > test_imgs.shape[0]:
        raise ValueError("test_samples exceeds 10,000")

    tr_idx = train_perm[:train_samples]
    va_idx = train_perm[train_samples : train_samples + val_samples]
    te_idx = test_perm[:test_samples]

    tx = train_imgs[tr_idx]
    vx = train_imgs[va_idx]
    ex = test_imgs[te_idx]
    if flatten:
        tx = tx.reshape(tx.shape[0], -1)
        vx = vx.reshape(vx.shape[0], -1)
        ex = ex.reshape(ex.shape[0], -1)

    ty = train_lbls[tr_idx]
    vy = train_lbls[va_idx]
    ey = test_lbls[te_idx]
    if one_hot:
        ty = F.one_hot(ty, num_classes=10).float()
        vy = F.one_hot(vy, num_classes=10).float()
        ey = F.one_hot(ey, num_classes=10).float()

    return DatasetSplits(
        name="mnist_flat" if flatten else "mnist_conv",
        train_x=tx,
        train_y=ty,
        val_x=vx,
        val_y=vy,
        test_x=ex,
        test_y=ey,
    )


def make_disjoint_pairs(
    x: torch.Tensor,
    y: torch.Tensor,
    num_pairs: int = 8,
    *,
    seed: int = 0,
) -> list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]:
    """Partition `(x, y)` into `num_pairs` strictly disjoint mini-batch pairs."""
    n = int(x.shape[0])
    k_chunks = 2 * int(num_pairs)
    if n < k_chunks:
        raise ValueError(f"Need at least {k_chunks} samples for {num_pairs} pairs, got {n}")
    chunk_size = n // k_chunks
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(n, generator=gen).to(x.device)

    pairs: list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = []
    for j in range(num_pairs):
        idx_a = perm[2 * j * chunk_size : (2 * j + 1) * chunk_size]
        idx_b = perm[(2 * j + 1) * chunk_size : (2 * j + 2) * chunk_size]
        pairs.append(((x[idx_a], y[idx_a]), (x[idx_b], y[idx_b])))
    return pairs
