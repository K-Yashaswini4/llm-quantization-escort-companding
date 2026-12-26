"""Codebook constructors, exact uint8 bit-packing, and group-absmax fake quantization."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.stats import norm
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Exact uint8 bit-packing (storage-parity proof)
# ---------------------------------------------------------------------------
def pack_indices(indices: torch.Tensor, bits: int) -> Tuple[torch.Tensor, tuple]:
    """Pack integer quantization indices (3-bit or 4-bit) tightly into uint8 bytes."""
    orig_shape = tuple(indices.shape)
    flat = indices.reshape(-1).to(torch.uint8)
    n = flat.numel()
    if bits == 4:
        if n % 2:
            flat = F.pad(flat, (0, 1))
        pairs = flat.view(-1, 2)
        packed = (pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)
        return packed, orig_shape
    if bits == 3:
        pad = (8 - (n % 8)) % 8
        if pad:
            flat = F.pad(flat, (0, pad))
        g = flat.view(-1, 8).to(torch.int32)
        b24 = (
            (g[:, 0] & 7)
            | ((g[:, 1] & 7) << 3)
            | ((g[:, 2] & 7) << 6)
            | ((g[:, 3] & 7) << 9)
            | ((g[:, 4] & 7) << 12)
            | ((g[:, 5] & 7) << 15)
            | ((g[:, 6] & 7) << 18)
            | ((g[:, 7] & 7) << 21)
        )
        packed = torch.stack(
            [
                (b24 & 0xFF).to(torch.uint8),
                ((b24 >> 8) & 0xFF).to(torch.uint8),
                ((b24 >> 16) & 0xFF).to(torch.uint8),
            ],
            dim=-1,
        ).reshape(-1)
        return packed, orig_shape
    raise ValueError(f"Unsupported bit-width: {bits}")


def unpack_indices(packed: torch.Tensor, bits: int, orig_shape: tuple) -> torch.Tensor:
    """Inverse of pack_indices: recover integer indices with original shape."""
    total = int(math.prod(orig_shape))
    if bits == 4:
        out = torch.stack([packed & 0x0F, (packed >> 4) & 0x0F], dim=-1).reshape(-1)[:total]
    elif bits == 3:
        b = packed.view(-1, 3).to(torch.int32)
        b24 = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        out = torch.stack([(b24 >> (3 * k)) & 7 for k in range(8)], dim=-1).reshape(-1)[:total]
    else:
        raise ValueError(f"Unsupported bit-width: {bits}")
    return out.to(torch.long).view(orig_shape)


def packed_weight_gb(n_params: int, bits: int, group_size: int = 128) -> float:
    """Exact packed payload in GiB: bits/weight + one 16-bit FP16 scale per group."""
    return (n_params * (bits + 16.0 / group_size) / 8.0) / (1024 ** 3)


# ---------------------------------------------------------------------------
# 2. Power-law (escort) companding codebook
# ---------------------------------------------------------------------------
def gamma_tag(gamma: float) -> str:
    """Canonical tag string for an escort exponent gamma."""
    if abs(gamma - 1.0 / 3.0) < 1e-3:
        return "g0.333_PD"
    return f"g{gamma:.2f}"


def make_escort_codebook(
    values: np.ndarray,
    bits: int,
    gamma: float,
    n_bins: int = 2048,
    eps_floor: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Power-law (escort) companding codebook (arXiv:2511.02728):
        p_gamma(x) proportional to p(x)^gamma,
        F_gamma(x) = normalized cumulative distribution of p_gamma.

    Places K = 2^bits reconstruction levels uniformly in [0, 1] companded space
    and maps them back via F_gamma^{-1}:
      - gamma = 0   -> Uniform quantizer
      - gamma = 0.1 -> Setting from arXiv:2511.02728 (IF-TEM intervals)
      - gamma = 1/3 -> Panter-Dite (1951) high-rate MSE-optimal compander
      - gamma = 1   -> Quantile (maximum-entropy / equal-probability) quantizer

    Returns:
        (codebook, comp_boundaries) as float32 NumPy arrays.
    """
    k = 2 ** bits
    if gamma == 0.0:
        b_edges = np.linspace(-1.0, 1.0, k + 1, dtype=np.float32)
        cb = 0.5 * (b_edges[:-1] + b_edges[1:])
        return cb.astype(np.float32), b_edges[1:-1].astype(np.float32)

    x = np.clip(np.asarray(values, dtype=np.float32).reshape(-1), -1.0, 1.0)
    edges = np.linspace(-1.0, 1.0, n_bins + 1)
    hist, _ = np.histogram(x, bins=edges)
    p = hist.astype(np.float64)
    p = p / max(p.sum(), 1e-12)

    # Raise empirical bin probabilities to power gamma; empty bins stay zero before floor
    p_g = np.where(p > 0.0, np.power(p, float(gamma)), 0.0) + eps_floor
    p_g /= p_g.sum()
    cdf = np.concatenate(([0.0], np.cumsum(p_g)))
    cdf[-1] = 1.0

    codebook = np.interp((np.arange(k) + 0.5) / k, cdf, edges).astype(np.float32)
    comp_boundaries = np.interp(np.arange(1, k) / k, cdf, edges).astype(np.float32)
    return codebook, comp_boundaries


def get_boundaries(cb: np.ndarray) -> np.ndarray:
    """Nearest-neighbor (midpoint) decision boundaries between sorted codebook levels."""
    return (0.5 * (cb[:-1] + cb[1:])).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Baseline codebooks: NormalFloat (NF) and Lloyd-Max
# ---------------------------------------------------------------------------
def make_normalfloat_codebook(bits: int, offset: float = 0.9677083) -> Tuple[np.ndarray, np.ndarray]:
    """NF baseline: levels at Gaussian quantiles scaled to [-1, 1] (QLoRA-style)."""
    k = 2 ** bits
    probs = np.linspace(1.0 - offset, offset, k)
    q = norm.ppf(probs).astype(np.float32)
    q = q / max(np.max(np.abs(q)), 1e-6)
    bounds = (0.5 * (q[:-1] + q[1:])).astype(np.float32)
    return q, bounds


def fit_lloyd_max_1d(
    values: np.ndarray,
    bits: int,
    n_iters: int = 50,
    max_samples: int = 200_000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lloyd-Max 1D scalar quantizer: iteratively minimizes mean squared error."""
    k = 2 ** bits
    x = np.clip(np.asarray(values, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if x.size > max_samples:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, size=max_samples, replace=False)]

    qs = np.linspace(0.5 / k, 1.0 - 0.5 / k, k)
    c = np.quantile(x, qs).astype(np.float64)
    for _ in range(n_iters):
        c.sort()
        mid = 0.5 * (c[:-1] + c[1:])
        assign = np.searchsorted(mid, x)
        nc = c.copy()
        for idx in range(k):
            mask = assign == idx
            if np.any(mask):
                nc[idx] = np.mean(x[mask])
        if np.max(np.abs(nc - c)) < 1e-6:
            c = nc
            break
        c = nc
    c.sort()
    c = c.astype(np.float32)
    bounds = (0.5 * (c[:-1] + c[1:])).astype(np.float32)
    return c, bounds


# ---------------------------------------------------------------------------
# 4. Chunked group-absmax fake quantization
# ---------------------------------------------------------------------------
def quantize_weight_tensor_with_stats(
    w_orig: torch.Tensor,
    cb_gpu: torch.Tensor,
    bounds_gpu: torch.Tensor,
    group_size: int = 128,
    chunk_elems: int = 4_194_304,
) -> Tuple[torch.Tensor, float, float]:
    """
    Apply group-absmax fake quantization to a weight tensor:
        s_g = max(|w_i| for i in group g)
        x_i = clip(w_i / s_g, -1, 1)
        w_hat_i = s_g * cb[bucketize(x_i, bounds)]

    Returns (dequantized_weight, signal_energy, error_energy).
    """
    orig_shape = w_orig.shape
    orig_dtype = w_orig.dtype
    device = cb_gpu.device
    flat_orig = w_orig.reshape(-1)
    n_total = flat_orig.numel()
    chunk_aligned = max(group_size, (chunk_elems // group_size) * group_size)

    out_chunks = []
    sig_sq_total = 0.0
    err_sq_total = 0.0

    for start in range(0, n_total, chunk_aligned):
        end = min(start + chunk_aligned, n_total)
        raw = flat_orig[start:end].to(device=device, dtype=torch.float32)
        n_cur = raw.numel()
        pad = (-n_cur) % group_size
        raw_p = F.pad(raw, (0, pad)) if pad else raw

        g = raw_p.view(-1, group_size)
        scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        x_norm = (g / scale).clamp(-1.0, 1.0).contiguous()
        idx = torch.bucketize(x_norm, bounds_gpu)
        q = (cb_gpu[idx] * scale).reshape(-1)[:n_cur]

        sig_sq_total += float(raw.double().pow(2).sum().item())
        err_sq_total += float((raw - q).double().pow(2).sum().item())
        out_chunks.append(q.to(orig_dtype))

    w_q = torch.cat(out_chunks, dim=0).view(orig_shape)
    return w_q, sig_sq_total, err_sq_total


def sqnr_db(sig_sq: float, err_sq: float) -> float:
    """Signal-to-quantization-noise ratio in decibels."""
    return 10.0 * math.log10(max(sig_sq, 1e-18) / max(err_sq, 1e-18))


def run_unit_tests(device: str | None = None) -> None:
    """Verify bit-packing round-trip, Panter-Dite optimality on Laplace, and chunk parity."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    for b in [3, 4]:
        idx = torch.randint(0, 2 ** b, (3, 19, 37))
        packed, shape = pack_indices(idx, b)
        unpacked = unpack_indices(packed, b, shape)
        assert torch.equal(idx, unpacked), f"Bit-packing round-trip failed for {b}-bit"

    rng = np.random.default_rng(0)
    lap = rng.laplace(0.0, 1.0, size=(2000, 128)).astype(np.float32)
    scale = np.maximum(np.max(np.abs(lap), axis=1, keepdims=True), 1e-8)
    x_lap = (lap / scale).reshape(-1)

    def _np_sqnr(x: np.ndarray, cb: np.ndarray, bnd: np.ndarray) -> float:
        q = cb[np.searchsorted(bnd, x)]
        return float(10.0 * np.log10(np.mean(x ** 2) / max(np.mean((x - q) ** 2), 1e-15)))

    s_unif = _np_sqnr(x_lap, *make_escort_codebook(x_lap, 3, 0.0))
    s_p1 = _np_sqnr(x_lap, *make_escort_codebook(x_lap, 3, 0.1))
    s_pd = _np_sqnr(x_lap, *make_escort_codebook(x_lap, 3, 1.0 / 3.0))
    s_q1 = _np_sqnr(x_lap, *make_escort_codebook(x_lap, 3, 1.0))
    s_lm = _np_sqnr(x_lap, *fit_lloyd_max_1d(x_lap, 3))
    assert s_pd > s_unif and s_pd > s_q1 and abs(s_pd - s_lm) < 0.25, "Panter-Dite check failed!"

    wt = torch.randn(256, 512, dtype=torch.float16)
    cb_pd, _ = make_escort_codebook(x_lap, 3, 1.0 / 3.0)
    cb_t = torch.tensor(cb_pd, device=device)
    bd_t = torch.tensor(get_boundaries(cb_pd), device=device)
    q1, sig1, err1 = quantize_weight_tensor_with_stats(wt, cb_t, bd_t, group_size=128, chunk_elems=1024)
    q2, sig2, err2 = quantize_weight_tensor_with_stats(wt, cb_t, bd_t, group_size=128, chunk_elems=10**9)
    assert torch.equal(q1, q2) and abs(sig1 - sig2) < 1e-3 and abs(err1 - err2) < 1e-3

    print("All unit tests PASSED!")
    print(
        f"Synthetic 3-bit Laplace SQNR (dB) -> Uniform={s_unif:.2f} | gamma=0.1={s_p1:.2f} | "
        f"Panter-Dite(1/3)={s_pd:.2f} | Quantile(1.0)={s_q1:.2f} | Lloyd-Max={s_lm:.2f}"
    )


if __name__ == "__main__":
    run_unit_tests()
