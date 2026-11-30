"""Compare edge / structure filters (and their scale) for the flattened std previews.

Companion of ``flatten_image.py``: same preprocessing (RPI, 1 mm iso), same slab logic
and same display orientation. Each filter is applied to the 3D volume, then one view of
the result is shown (``--view``) in one plane (``--plane``), in a grid with one row per
filter and one column per scale ``--sigmas`` (in mm).

The top row is a reference: raw mean over the slab, raw std, and the
``flatten_image.py`` default (relative Scharr std).

Filters (``--filters``, all by default):

  scharr     SmaugLab 3x3x3 Scharr magnitude after a Gaussian pre-smoothing of sigma
             (sigma = 0: no smoothing, i.e. what flatten_image.py uses)
  gradmag    Gaussian gradient magnitude at sigma (derivative-of-Gaussian, the standard
             way of choosing the kernel size of an edge detector)
  log        |Laplacian of Gaussian| * sigma^2 (scale-normalised): thin bright/dark bands
             such as discs and CSF respond at sigma ~ half their thickness
  dog        |G(sigma) - G(1.6 sigma)|: band-pass, a cheap LoG approximation
  plate      Hessian "plate" response: |largest-magnitude eigenvalue| * sigma^2, only where
             the two other eigenvalues are small. Picks out sheet-like structures
             (discs, endplates, cord / CSF borders seen edge-on), ignores blobs and texture
  localnorm  local contrast normalisation (I - mean) / std, both Gaussian-weighted at
             4 * sigma: amplitude invariant by construction, not an edge filter

``--relative`` divides every filter output except ``localnorm`` by the smoothed local
intensity (``flatten_image.relative_scharr`` logic, box of ``--norm-mm``).

Usage:
    python compare_edge_filters.py <image.nii.gz> [-o grid.png] [--sigmas 0 1 2 3]
        [--filters scharr gradmag log dog plate localnorm] [--view slab-std|full-std|mid-slice]
        [--plane sagittal|coronal] [--relative] [--slab-mm 10]

Needs ``discslabel`` and ``scipy``.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
from scipy import ndimage as ndi

from flatten_image import (
    SCHARR_GAIN,
    box_mean,
    flattened_views,
    preprocess,
    relative_scharr,
    scharr_magnitude,
    to_display,
    to_display_coronal,
)

FILTERS = ["scharr", "gradmag", "log", "dog", "plate", "localnorm"]
VIEW_INDEX = {"mid-slice": 1, "slab-std": 2, "full-std": 3}


# --- filters: (volume, sigma in voxels) -> volume ------------------------------------------


def f_scharr(vol: np.ndarray, s: float) -> np.ndarray:
    if s > 0:
        vol = ndi.gaussian_filter(vol, s)
    return scharr_magnitude(vol) / SCHARR_GAIN


def f_gradmag(vol: np.ndarray, s: float) -> np.ndarray:
    return ndi.gaussian_gradient_magnitude(vol, max(s, 0.5))


def f_log(vol: np.ndarray, s: float) -> np.ndarray:
    s = max(s, 0.5)
    return np.abs(ndi.gaussian_laplace(vol, s)) * s**2


def f_dog(vol: np.ndarray, s: float) -> np.ndarray:
    s = max(s, 0.5)
    return np.abs(ndi.gaussian_filter(vol, s) - ndi.gaussian_filter(vol, 1.6 * s))


def f_plate(vol: np.ndarray, s: float, chunk: int = 8) -> np.ndarray:
    """Plate-ness from the Hessian eigenvalues (|l1| <= |l2| <= |l3|).

    A plate has |l3| large and l1, l2 ~ 0; a tube has |l2| ~ |l3|, a blob all three
    large. Response = |l3| * exp(-(|l2| / |l3|)^2 / (2 * 0.5^2)), scale-normalised by s^2.
    """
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
        ev = np.linalg.eigvalsh(h)
        ev = np.take_along_axis(ev, np.argsort(np.abs(ev), axis=-1), axis=-1)
        l2, l3 = np.abs(ev[..., 1]), np.abs(ev[..., 2])
        out[sl] = l3 * np.exp(-((l2 / (l3 + 1e-6)) ** 2) / (2 * 0.5**2))
    return out


def f_localnorm(vol: np.ndarray, s: float) -> np.ndarray:
    w = 4 * max(s, 0.5)
    mean = ndi.gaussian_filter(vol, w)
    var = ndi.gaussian_filter((vol - mean) ** 2, w)
    eps = 0.01 * float(np.percentile(vol, 99))
    return (vol - mean) / (np.sqrt(var) + eps)


FILTER_FUNCS = {
    "scharr": f_scharr,
    "gradmag": f_gradmag,
    "log": f_log,
    "dog": f_dog,
    "plate": f_plate,
    "localnorm": f_localnorm,
}


def local_intensity(vol: np.ndarray, norm_mm: float, resolution_mm: float, eps_frac: float = 0.05) -> np.ndarray:
    """Denominator of the relative filters, same as ``flatten_image.relative_scharr``."""
    size = max(1, int(round(norm_mm / resolution_mm)))
    size += 1 - size % 2
    eps = eps_frac * float(np.percentile(np.abs(vol), 99)) + 1e-6
    return box_mean(np.abs(vol), size) + eps


# --- display ----------------------------------------------------------------------------


def show(ax, view: np.ndarray, disp_fn, title: str) -> None:
    disp = disp_fn(view)
    vmin, vmax = np.percentile(disp, [1.0, 99.0])
    if vmax <= vmin:
        vmin, vmax = float(disp.min()), float(disp.max()) + 1e-6
    ax.imshow(disp, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="Input NIfTI image.")
    parser.add_argument("-o", "--out", default=None, help="Save the figure to this PNG instead of showing it.")
    parser.add_argument("--filters", nargs="+", choices=FILTERS, default=FILTERS)
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0.0, 1.0, 2.0, 3.0], help="Scales in mm.")
    parser.add_argument("--view", choices=list(VIEW_INDEX), default="slab-std")
    parser.add_argument("--plane", choices=["sagittal", "coronal"], default="sagittal")
    parser.add_argument("--relative", action="store_true", help="Divide by the smoothed local intensity.")
    parser.add_argument("--norm-mm", type=float, default=5.0, help="Box size of the local intensity (default: 5).")
    parser.add_argument("--slab-mm", type=float, default=10.0)
    parser.add_argument("--orientation", default="RPI")
    parser.add_argument("--resolution", type=float, default=1.0)
    args = parser.parse_args()

    import matplotlib

    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = preprocess(args.image, args.orientation, args.resolution)
    axis, disp_fn = (0, to_display) if args.plane == "sagittal" else (1, to_display_coronal)
    vi = VIEW_INDEX[args.view]

    def view_of(std_data: np.ndarray | None, idx: int = vi):
        views = flattened_views(data, axis, args.slab_mm, args.resolution, std_data)
        title, view = list(views.items())[idx]
        return title, view

    denom = local_intensity(data, args.norm_mm, args.resolution) if args.relative else None

    n_rows, n_cols = 1 + len(args.filters), max(3, len(args.sigmas))
    h, w = disp_fn(data[(slice(None),) * axis + (0,)]).shape
    panel_w = 3.5
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(panel_w * n_cols, panel_w * h / w * n_rows + 1), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")

    # reference row
    t_mean, v_mean = view_of(None, 0)
    show(axes[0, 0], v_mean, disp_fn, f"ref: {t_mean}")
    t_raw, v_raw = view_of(None, vi)
    show(axes[0, 1], v_raw, disp_fn, f"ref raw: {t_raw}")
    t_rs, v_rs = view_of(relative_scharr(data, args.norm_mm, args.resolution))
    show(axes[0, 2], v_rs, disp_fn, "ref flatten_image (rel. Scharr)")

    for r, name in enumerate(args.filters, start=1):
        for c, sigma_mm in enumerate(args.sigmas):
            t0 = time.time()
            out = FILTER_FUNCS[name](data, sigma_mm / args.resolution).astype(np.float32)
            if denom is not None and name != "localnorm":
                out /= denom
            title, view = view_of(out)
            print(f"{name:9s} sigma={sigma_mm:g} mm  {time.time() - t0:5.1f} s")
            show(axes[r, c], view, disp_fn, f"{name} σ={sigma_mm:g} mm")
            axes[r, c].axis("on")
        axes[r, 0].set_ylabel(name, fontsize=12)

    rel = ", relative" if args.relative else ""
    fig.suptitle(
        f"{os.path.basename(args.image)} — {args.plane}, {args.view} ({args.slab_mm:g} mm slab){rel}", fontsize=13
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))  # room for the suptitle
    if args.out:
        fig.savefig(args.out, dpi=100, bbox_inches="tight")
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
