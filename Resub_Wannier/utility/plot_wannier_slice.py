#!/usr/bin/env python3
"""
Plot a 2D slice from a Wannier90 XSF grid file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as e:
    raise SystemExit("matplotlib is required for plotting: pip install matplotlib") from e


def read_xsf_datagrid(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    idx = None
    for i, ln in enumerate(lines):
        up = ln.strip().upper()
        if up.startswith("BEGIN_DATAGRID_3D"):
            idx = i
            break
    if idx is None:
        raise ValueError("BEGIN_DATAGRID_3D block not found in XSF file.")

    dims = [int(x) for x in lines[idx + 1].split()]
    if len(dims) != 3:
        raise ValueError("Invalid grid dimensions line in XSF file.")
    nx, ny, nz = dims

    origin = np.array([float(x) for x in lines[idx + 2].split()], dtype=float)
    a1 = np.array([float(x) for x in lines[idx + 3].split()], dtype=float)
    a2 = np.array([float(x) for x in lines[idx + 4].split()], dtype=float)
    a3 = np.array([float(x) for x in lines[idx + 5].split()], dtype=float)

    vals = []
    for ln in lines[idx + 6 :]:
        up = ln.strip().upper()
        if up.startswith("END_DATAGRID_3D"):
            break
        vals.extend(ln.split())

    data = np.array([float(x) for x in vals], dtype=float)
    if data.size != nx * ny * nz:
        raise ValueError(f"Expected {nx*ny*nz} values, got {data.size}.")

    data = data.reshape((nz, ny, nx))
    return data, origin, np.vstack([a1, a2, a3])


def plot_slice(
    data: np.ndarray,
    origin: np.ndarray,
    lattice: np.ndarray,
    z_index: int,
    out_path: Path,
    use_abs: bool,
    use_density: bool,
    cmap: str,
    nan_to_zero: bool,
    origin_shift: Tuple[float, float],
) -> None:
    nz, ny, nx = data.shape
    if z_index < 0 or z_index >= nz:
        raise ValueError(f"z_index {z_index} out of range for nz={nz}.")

    u = np.linspace(0.0, 1.0, nx)
    v = np.linspace(0.0, 1.0, ny)
    U, V = np.meshgrid(u, v, indexing="ij")
    w = 0.0 if nz == 1 else z_index / (nz - 1)

    a1, a2, a3 = lattice
    X = origin[0] + origin_shift[0] + U * a1[0] + V * a2[0] + w * a3[0]
    Y = origin[1] + origin_shift[1] + U * a1[1] + V * a2[1] + w * a3[1]

    z = data[z_index].T

    if use_density:
        z = np.abs(z) ** 2
    elif use_abs:
        z = np.abs(z)
    if nan_to_zero:
        z = np.nan_to_num(z, nan=0.0)

    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(X, Y, z, shading="auto", cmap=cmap)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Wannier slice z={z_index}")
    label = "|WF|^2" if use_density else "|WF|" if use_abs else "WF"
    fig.colorbar(pcm, ax=ax, label=label)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _parse_line_arg(arg: str) -> Tuple[float, float, float, float]:
    parts = arg.replace(",", " ").split()
    if len(parts) != 4:
        raise ValueError("line must have 4 values: x0,y0,x1,y1")
    return tuple(float(x) for x in parts)  # type: ignore[return-value]


def plot_line(
    data: np.ndarray,
    origin: np.ndarray,
    lattice: np.ndarray,
    z_index: int,
    out_path: Path,
    use_abs: bool,
    use_density: bool,
    cmap: str,
    nan_to_zero: bool,
    line: Tuple[float, float, float, float],
    npoints: int,
    line_fractional: bool,
    origin_shift: Tuple[float, float],
) -> None:
    nz, ny, nx = data.shape
    if z_index < 0 or z_index >= nz:
        raise ValueError(f"z_index {z_index} out of range for nz={nz}.")

    a1 = lattice[0]
    a2 = lattice[1]
    origin_xy = origin[:2] + np.array(origin_shift, dtype=float)
    A2 = np.column_stack([a1[:2], a2[:2]])
    A2_inv = np.linalg.inv(A2)

    x0, y0, x1, y1 = line
    if line_fractional:
        r0 = origin_xy + x0 * a1[:2] + y0 * a2[:2]
        r1 = origin_xy + x1 * a1[:2] + y1 * a2[:2]
    else:
        r0 = np.array([x0, y0], dtype=float)
        r1 = np.array([x1, y1], dtype=float)

    tvals = np.linspace(0.0, 1.0, npoints)
    rs = r0[None, :] + (r1 - r0)[None, :] * tvals[:, None]
    dists = np.linalg.norm(rs - r0[None, :], axis=1)

    uv = (rs - origin_xy[None, :]) @ A2_inv
    u = np.mod(uv[:, 0], 1.0)
    v = np.mod(uv[:, 1], 1.0)
    x = u * nx
    y = v * ny
    i0 = np.floor(x).astype(int) % nx
    j0 = np.floor(y).astype(int) % ny
    i1 = (i0 + 1) % nx
    j1 = (j0 + 1) % ny
    tx = x - np.floor(x)
    ty = y - np.floor(y)

    zgrid = data[z_index]
    vals = (
        (1 - tx) * (1 - ty) * zgrid[j0, i0]
        + tx * (1 - ty) * zgrid[j0, i1]
        + (1 - tx) * ty * zgrid[j1, i0]
        + tx * ty * zgrid[j1, i1]
    )
    if use_density:
        vals = np.abs(vals) ** 2
    elif use_abs:
        vals = np.abs(vals)
    if nan_to_zero:
        vals = np.nan_to_num(vals, nan=0.0)

    fig, ax = plt.subplots()
    ax.plot(dists, vals, color=plt.get_cmap(cmap)(0.8))
    ax.set_xlabel("distance")
    ylabel = "|WF|^2" if use_density else "|WF|" if use_abs else "WF"
    ax.set_ylabel(ylabel)
    ax.set_title("Wannier line cut")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("xsf", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--z-index", type=int, default=0)
    ap.add_argument("--abs", action="store_true", dest="use_abs")
    ap.add_argument("--density", action="store_true",
                    help="plot |WF|^2 instead of WF")
    ap.add_argument("--cmap", default="viridis")
    ap.add_argument("--nan-to-zero", action="store_true",
                    help="replace NaNs with zero before plotting")
    ap.add_argument("--line", default=None,
                    help="plot a line cut: x0,y0,x1,y1 in Cartesian coords")
    ap.add_argument("--line-fractional", action="store_true",
                    help="interpret line coords as fractional (u,v) of a1,a2")
    ap.add_argument("--npoints", type=int, default=200)
    ap.add_argument("--origin-shift", type=float, nargs=2, default=[0.0, 0.0],
                    help="shift x,y origin for plotting")
    args = ap.parse_args()

    out_path = args.out
    if out_path is None:
        out_path = args.xsf.with_suffix(".png")

    data, origin, lattice = read_xsf_datagrid(args.xsf)
    if args.line is None:
        plot_slice(
            data,
            origin,
            lattice,
            args.z_index,
            out_path,
            args.use_abs,
            args.density,
            args.cmap,
            args.nan_to_zero,
            (args.origin_shift[0], args.origin_shift[1]),
        )
    else:
        line = _parse_line_arg(args.line)
        plot_line(
            data,
            origin,
            lattice,
            args.z_index,
            out_path,
            args.use_abs,
            args.density,
            args.cmap,
            args.nan_to_zero,
            line,
            args.npoints,
            args.line_fractional,
            (args.origin_shift[0], args.origin_shift[1]),
        )


if __name__ == "__main__":
    main()
