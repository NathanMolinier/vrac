""""See-through" projections: a whole-volume projection that reads like a median slice.

Companion of ``flatten_image.py`` / ``compare_edge_filters.py`` (same preprocessing and
display). The volume is projected along R-L (``--plane sagittal``) or P-A
(``--plane coronal``) using all slices, and the grid compares

  rows = what is projected (all relative to the smoothed local intensity):
    intensity      raw intensity (no edge filter, no relative normalisation)
    gradmag        Gaussian gradient magnitude at sigma, isotropic
    grad-oriented  same, keeping only edges *parallel to the projection ray*: the gradient
                   component in the display plane, weighted by (|g_inplane| / |g|)^p
    plate          Hessian plate response at sigma (see compare_edge_filters.f_plate)
    plate-oriented same, weighted by (1 - n_ray^2)^(p/2), n = plate normal: keeps sheets
                   seen edge-on (endplates/discs, canal walls, vertebral body walls),
                   drops sheets facing the viewer (ribs, muscle borders, brain sulci)

  columns = how the slices are combined:
    mean, p90 (90th percentile), max, std

Why: a structure that runs along the projection axis (disc, canal, vertebral body walls)
gives the same response in many slices, so it adds up in mean / p90 but has a *low* std.
Orienting the filter removes the clutter seen face-on, which is what makes the std / mean
of an isotropic edge map look like a jumble of the whole body.

``--center-mm`` additionally weights slices with a Gaussian of that FWHM centred on the
middle slice (a soft slab instead of all slices; 0 = uniform, the default).

Usage:
    python see_through.py <image.nii.gz> [-o grid.png] [--plane sagittal|coronal]
        [--sigma 2] [--power 4] [--norm-mm 5] [--center-mm 0]
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
from scipy import ndimage as ndi

from compare_edge_filters import f_gradmag, f_plate, local_intensity, show
from flatten_image import flattened_views, preprocess, to_display, to_display_coronal

AGGREGATORS = ["mean", "p90", "max", "std"]


def oriented_gradient(vol: np.ndarray, s: float, axis: int, power: float) -> np.ndarray:
    """In-plane gradient magnitude, weighted by how perpendicular the gradient is to ``axis``."""
    s = max(s, 0.5)
    g2 = np.zeros_like(vol)
    g_ax2 = None
    for a in range(3):
        order = [0, 0, 0]
        order[a] = 1
        ga2 = ndi.gaussian_filter(vol, s, order=order) ** 2
        g2 += ga2
        if a == axis:
            g_ax2 = ga2
    inplane = np.sqrt(np.maximum(g2 - g_ax2, 0))
    return inplane * (inplane / (np.sqrt(g2) + 1e-6)) ** power


def oriented_plate(vol: np.ndarray, s: float, axis: int, power: float, chunk: int = 8) -> np.ndarray:
    """Plate response (as ``f_plate``) times (1 - n_axis^2)^(power/2), n = plate normal."""
    s = max(s, 0.5)
    orders = [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    hxx, hyy, hzz, hxy, hxz, hyz = (ndi.gaussian_filter(vol, s, order=o) * s**2 for o in orders)
    out = np.empty_like(vol)
    for i in range(0, vol.shape[0], chunk):
        sl = slice(i, i + chunk)
        h = np.stack(
            [
                np.stack([hxx[sl], hxy[sl], hxz[sl]], -1),
                np.stack([hxy[sl], hyy[sl], hyz[sl]], -1),
                np.stack([hxz[sl], hyz[sl], hzz[sl]], -1),
            ],
            -2,
        )
        ev, evec = np.linalg.eigh(h)
        order = np.argsort(np.abs(ev), axis=-1)
        ev = np.take_along_axis(ev, order, axis=-1)
        l2, l3 = np.abs(ev[..., 1]), np.abs(ev[..., 2])
        normal = np.take_along_axis(evec, order[..., None, 2:3], axis=-1)[..., 0]  # (..., 3)
        plate = l3 * np.exp(-((l2 / (l3 + 1e-6)) ** 2) / (2 * 0.5**2))
        out[sl] = plate * (1 - normal[..., axis] ** 2) ** (power / 2)
    return out


def project(vol: np.ndarray, axis: int, how: str, weights: np.ndarray | None) -> np.ndarray:
    """Combine all slices along ``axis``; ``weights`` (1D, along axis) for mean / std only."""
    v = np.moveaxis(vol, axis, 0)
    if how == "max":
        return v.max(0)
    if how == "p90":
        return np.percentile(v, 90, axis=0)
    w = np.ones(v.shape[0]) if weights is None else weights
    w = (w / w.sum())[:, None, None]
    mean = (w * v).sum(0)
    if how == "mean":
        return mean
    return np.sqrt((w * (v - mean) ** 2).sum(0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="Input NIfTI image.")
    parser.add_argument("-o", "--out", default=None, help="Save the figure to this PNG instead of showing it.")
    parser.add_argument("--plane", choices=["sagittal", "coronal"], default="sagittal")
    parser.add_argument("--sigma", type=float, default=2.0, help="Filter scale in mm (default: 2).")
    parser.add_argument("--power", type=float, default=4.0, help="Orientation selectivity exponent (default: 4).")
    parser.add_argument("--norm-mm", type=float, default=5.0, help="Box size of the local intensity (default: 5).")
    parser.add_argument("--center-mm", type=float, default=0.0, help="FWHM of a centred slice weighting (0: off).")
    parser.add_argument("--orientation", default="RPI")
    parser.add_argument("--resolution", type=float, default=1.0)
    args = parser.parse_args()

    import matplotlib

    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = preprocess(args.image, args.orientation, args.resolution)
    axis, disp_fn = (0, to_display) if args.plane == "sagittal" else (1, to_display_coronal)
    s = args.sigma / args.resolution
    denom = local_intensity(data, args.norm_mm, args.resolution)

    weights = None
    if args.center_mm > 0:
        n = data.shape[axis]
        sd = args.center_mm / args.resolution / 2.355
        weights = np.exp(-0.5 * ((np.arange(n) - n // 2) / sd) ** 2)

    features = {
        "intensity": lambda: data,
        "gradmag": lambda: f_gradmag(data, s) / denom,
        "grad-oriented": lambda: oriented_gradient(data, s, axis, args.power) / denom,
        "plate": lambda: f_plate(data, s) / denom,
        "plate-oriented": lambda: oriented_plate(data, s, axis, args.power) / denom,
    }

    n_rows, n_cols = 1 + len(features), len(AGGREGATORS)
    h, w = disp_fn(np.take(data, 0, axis=axis)).shape
    panel_w = 3.5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(panel_w * n_cols, panel_w * h / w * n_rows + 1), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    views = list(flattened_views(data, axis, 10.0, args.resolution).items())
    show(axes[0, 0], views[1][1], disp_fn, f"ref: {views[1][0]}")
    show(axes[0, 1], views[0][1], disp_fn, f"ref: {views[0][0]}")

    for r, (name, fn) in enumerate(features.items(), start=1):
        t0 = time.time()
        vol = fn().astype(np.float32)
        for c, how in enumerate(AGGREGATORS):
            show(axes[r, c], project(vol, axis, how, weights), disp_fn, f"{name} — {how}")
            axes[r, c].axis("on")
        axes[r, 0].set_ylabel(name, fontsize=12)
        print(f"{name:15s} {time.time() - t0:5.1f} s")

    centre = f", centre FWHM {args.center_mm:g} mm" if args.center_mm > 0 else ", all slices"
    fig.suptitle(
        f"{os.path.basename(args.image)} — {args.plane} projection{centre}, σ={args.sigma:g} mm, p={args.power:g}",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    if args.out:
        fig.savefig(args.out, dpi=100, bbox_inches="tight")
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
