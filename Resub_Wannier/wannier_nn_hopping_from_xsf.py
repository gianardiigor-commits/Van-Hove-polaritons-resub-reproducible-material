#!/usr/bin/env python3
"""
Compute hopping parameters.

Default method ("wannier90") reproduces Wannier90:
  H_mn(R) = (1/Nk) sum_k exp(-i 2π k·R) [U†(k) E(k) U(k)]_mn
using chk.chk.fmt (U matrices, k-points) and chk.eig (band energies).

Optional method ("xsf") computes the real-space integral
<w1|H|w2(R)> from the XSF grids for comparison.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def read_xsf(path: Path):
    lines = path.read_text().splitlines()

    primvec = None
    for i, ln in enumerate(lines):
        if ln.strip() == "PRIMVEC":
            primvec = np.array(
                [[float(x) for x in lines[i + 1].split()],
                 [float(x) for x in lines[i + 2].split()],
                 [float(x) for x in lines[i + 3].split()]],
                dtype=float,
            )
            break
    if primvec is None:
        raise ValueError(f"PRIMVEC not found in {path}")

    # Find datagrid block
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("BEGIN_DATAGRID_3D"):
            start = i
            break
    if start is None:
        raise ValueError(f"BEGIN_DATAGRID_3D not found in {path}")

    dims = [int(x) for x in lines[start + 1].split()]
    nx, ny, nz = dims
    origin = np.array([float(x) for x in lines[start + 2].split()], dtype=float)
    v1 = np.array([float(x) for x in lines[start + 3].split()], dtype=float)
    v2 = np.array([float(x) for x in lines[start + 4].split()], dtype=float)
    v3 = np.array([float(x) for x in lines[start + 5].split()], dtype=float)

    # Read data values
    nvals = nx * ny * nz
    data_vals: List[float] = []
    for ln in lines[start + 6 :]:
        if ln.strip().startswith("END_DATAGRID_3D"):
            break
        if not ln.strip():
            continue
        data_vals.extend(float(x) for x in ln.split())
        if len(data_vals) >= nvals:
            break
    if len(data_vals) < nvals:
        raise ValueError(f"Not enough data values in {path}")

    data = np.array(data_vals[:nvals], dtype=float).reshape((nx, ny, nz), order="C")
    return {
        "primvec": primvec,
        "dims": (nx, ny, nz),
        "origin": origin,
        "grid_vecs": np.array([v1, v2, v3], dtype=float),
        "data": data,
    }


def lattice_vectors_from_params(kL: float, Lz: float) -> Tuple[np.ndarray, np.ndarray]:
    L = math.pi / kL
    A = np.array(
        [
            [L, L, 0.0],
            [L, -L, 0.0],
            [0.0, 0.0, Lz],
        ],
        dtype=float,
    )
    B = 2.0 * math.pi * np.linalg.inv(A).T
    return A, B


def fourier_coeffs_checkerboard(V0: float, gap: float) -> dict:
    c = 0.0 if V0 == 0.0 else gap / (4.0 * V0)
    d = {}
    d[(0, 0, 0)] = -V0
    d[(1, 1, 0)] = d.get((1, 1, 0), 0.0) + (-V0 / 4.0)
    d[(-1, -1, 0)] = d.get((-1, -1, 0), 0.0) + (-V0 / 4.0)
    d[(1, -1, 0)] = d.get((1, -1, 0), 0.0) + (-V0 / 4.0)
    d[(-1, 1, 0)] = d.get((-1, 1, 0), 0.0) + (-V0 / 4.0)
    d[(1, 0, 0)] = d.get((1, 0, 0), 0.0) + (-V0 * c / 2.0)
    d[(-1, 0, 0)] = d.get((-1, 0, 0), 0.0) + (-V0 * c / 2.0)
    d[(0, 1, 0)] = d.get((0, 1, 0), 0.0) + (-V0 * c / 2.0)
    d[(0, -1, 0)] = d.get((0, -1, 0), 0.0) + (-V0 * c / 2.0)
    return d


def pw_basis(Gmax: int) -> Tuple[np.ndarray, dict]:
    gs = []
    for gx in range(-Gmax, Gmax + 1):
        for gy in range(-Gmax, Gmax + 1):
            gs.append((gx, gy, 0))
    G = np.array(gs, dtype=int)
    idx = {(int(g[0]), int(g[1]), int(g[2])): i for i, g in enumerate(G)}
    return G, idx


def build_Hk(k_cart: np.ndarray, G_int: np.ndarray, B: np.ndarray, Vdiff: dict, kL: float) -> np.ndarray:
    G_cart = G_int @ B
    kk = k_cart[None, :] + G_cart
    T = np.sum(kk[:, :2] ** 2, axis=1) / (kL ** 2)
    M = G_int.shape[0]
    H = np.zeros((M, M), dtype=complex)
    np.fill_diagonal(H, T)
    for i in range(M):
        gi = tuple(int(x) for x in G_int[i])
        for j in range(M):
            gj = tuple(int(x) for x in G_int[j])
            diff = (gi[0] - gj[0], gi[1] - gj[1], 0)
            v = Vdiff.get(diff, 0.0)
            if v != 0.0:
                H[i, j] += v
    return H


def harmonic_operator_gg(
    G_int: np.ndarray,
    idx: dict,
    gvec: Tuple[int, int, int],
    coeff_pos: complex,
    coeff_neg: complex,
) -> np.ndarray:
    M = G_int.shape[0]
    O = np.zeros((M, M), dtype=complex)
    for i in range(M):
        gi = tuple(int(x) for x in G_int[i])
        gp = gvec
        gm = (-gvec[0], -gvec[1], -gvec[2])
        jp = idx.get((gi[0] - gp[0], gi[1] - gp[1], gi[2] - gp[2]))
        if jp is not None:
            O[i, jp] += coeff_pos
        jm = idx.get((gi[0] - gm[0], gi[1] - gm[1], gi[2] - gm[2]))
        if jm is not None:
            O[i, jm] += coeff_neg
    return O


def read_chk_fmt(path: Path):
    lines = path.read_text().splitlines()
    if not lines:
        raise ValueError(f"Empty chk file: {path}")

    header = lines[0].strip()
    tokens = iter(" ".join(lines[1:]).split())

    def next_int() -> int:
        return int(next(tokens))

    def next_float() -> float:
        return float(next(tokens))

    num_bands = next_int()
    num_exclude = next_int()
    exclude_bands = [next_int() for _ in range(num_exclude)]

    real_lattice = np.array([next_float() for _ in range(9)], dtype=float).reshape(3, 3)
    recip_lattice = np.array([next_float() for _ in range(9)], dtype=float).reshape(3, 3)

    num_kpts = next_int()
    mp_grid = [next_int(), next_int(), next_int()]
    kpt_latt = np.array([next_float() for _ in range(3 * num_kpts)], dtype=float).reshape(num_kpts, 3)

    nntot = next_int()
    num_wann = next_int()
    checkpoint = next(tokens)
    have_disentangled = next_int() == 1

    u_matrix_opt = None
    lwindow = None
    ndimwin = None
    if have_disentangled:
        _omega_inv = next_float()
        lwindow = np.array([next_int() for _ in range(num_bands * num_kpts)], dtype=int).reshape(
            (num_bands, num_kpts), order="F"
        ).astype(bool)
        ndimwin = [next_int() for _ in range(num_kpts)]
        vals = []
        for _ in range(num_bands * num_wann * num_kpts):
            vals.append(complex(next_float(), next_float()))
        u_matrix_opt = np.array(vals, dtype=complex).reshape((num_bands, num_wann, num_kpts), order="F")

    vals = []
    for _ in range(num_wann * num_wann * num_kpts):
        vals.append(complex(next_float(), next_float()))
    u_matrix = np.array(vals, dtype=complex).reshape((num_wann, num_wann, num_kpts), order="F")

    return {
        "header": header,
        "num_bands": num_bands,
        "num_exclude": num_exclude,
        "exclude_bands": exclude_bands,
        "real_lattice": real_lattice,
        "recip_lattice": recip_lattice,
        "num_kpts": num_kpts,
        "mp_grid": mp_grid,
        "kpt_latt": kpt_latt,
        "nntot": nntot,
        "num_wann": num_wann,
        "checkpoint": checkpoint,
        "have_disentangled": have_disentangled,
        "lwindow": lwindow,
        "ndimwin": ndimwin,
        "u_matrix_opt": u_matrix_opt,
        "u_matrix": u_matrix,
    }


def read_unk(path: Path, num_bands: int):
    with path.open() as f:
        header = f.readline().split()
        if len(header) != 5:
            raise ValueError(f"Unexpected UNK header in {path}")
        nx, ny, nz, kpt_idx, nbnd = map(int, header)
        if nbnd != num_bands:
            raise ValueError(f"UNK bands mismatch in {path}: {nbnd} vs {num_bands}")
        ngrid = nx * ny * nz
        data = np.zeros((num_bands, ngrid), dtype=complex)
        for b in range(num_bands):
            for i in range(ngrid):
                re, im = f.readline().split()
                data[b, i] = complex(float(re), float(im))
    return nx, ny, nz, kpt_idx, data


def unk_available() -> bool:
    return Path(f"UNK{1:05d}.1").exists()


def operator_grid_cos2x(nx: int, ny: int, nz: int, real_lattice: np.ndarray) -> np.ndarray:
    # Grid coords: r = frac @ real_lattice, frac=(ix/nx,iy/ny,iz/nz) with ix,iy,iz in [0..n-1]
    ix = np.arange(nx, dtype=float)
    iy = np.arange(ny, dtype=float)
    iz = np.arange(nz, dtype=float)
    fx = ix / nx
    fy = iy / ny
    fz = iz / nz

    # Build r_x, r_y on grid (nz usually 1)
    # Use broadcasting for efficiency
    # r = fx*a1 + fy*a2 + fz*a3
    a1, a2, a3 = real_lattice
    x = fx[:, None, None] * a1[0] + fy[None, :, None] * a2[0] + fz[None, None, :] * a3[0]
    y = fx[:, None, None] * a1[1] + fy[None, :, None] * a2[1] + fz[None, None, :] * a3[1]
    return np.cos(2.0 * x)


def operator_grid_sin2x(nx: int, ny: int, nz: int, real_lattice: np.ndarray) -> np.ndarray:
    ix = np.arange(nx, dtype=float)
    iy = np.arange(ny, dtype=float)
    iz = np.arange(nz, dtype=float)
    fx = ix / nx
    fy = iy / ny
    fz = iz / nz
    a1, a2, a3 = real_lattice
    x = fx[:, None, None] * a1[0] + fy[None, :, None] * a2[0] + fz[None, None, :] * a3[0]
    return np.sin(2.0 * x)


def operator_grid_sinx(nx: int, ny: int, nz: int, real_lattice: np.ndarray) -> np.ndarray:
    ix = np.arange(nx, dtype=float)
    iy = np.arange(ny, dtype=float)
    iz = np.arange(nz, dtype=float)
    fx = ix / nx
    fy = iy / ny
    fz = iz / nz
    a1, a2, a3 = real_lattice
    x = fx[:, None, None] * a1[0] + fy[None, :, None] * a2[0] + fz[None, None, :] * a3[0]
    return np.sin(x)


def operator_grid_cosx(nx: int, ny: int, nz: int, real_lattice: np.ndarray) -> np.ndarray:
    ix = np.arange(nx, dtype=float)
    iy = np.arange(ny, dtype=float)
    iz = np.arange(nz, dtype=float)
    fx = ix / nx
    fy = iy / ny
    fz = iz / nz
    a1, a2, a3 = real_lattice
    x = fx[:, None, None] * a1[0] + fy[None, :, None] * a2[0] + fz[None, None, :] * a3[0]
    return np.cos(x)


def operator_grid_cos4x(nx: int, ny: int, nz: int, real_lattice: np.ndarray) -> np.ndarray:
    ix = np.arange(nx, dtype=float)
    iy = np.arange(ny, dtype=float)
    iz = np.arange(nz, dtype=float)
    fx = ix / nx
    fy = iy / ny
    fz = iz / nz
    a1, a2, a3 = real_lattice
    x = fx[:, None, None] * a1[0] + fy[None, :, None] * a2[0] + fz[None, None, :] * a3[0]
    return np.cos(4.0 * x)


def operator_grid_cos2xcos2y(nx: int, ny: int, nz: int, real_lattice: np.ndarray) -> np.ndarray:
    ix = np.arange(nx, dtype=float)
    iy = np.arange(ny, dtype=float)
    iz = np.arange(nz, dtype=float)
    fx = ix / nx
    fy = iy / ny
    fz = iz / nz
    a1, a2, a3 = real_lattice
    x = fx[:, None, None] * a1[0] + fy[None, :, None] * a2[0] + fz[None, None, :] * a3[0]
    y = fx[:, None, None] * a1[1] + fy[None, :, None] * a2[1] + fz[None, None, :] * a3[1]
    return np.cos(2.0 * x) * np.cos(2.0 * y)


def read_eig(path: Path, num_bands: int, num_kpts: int) -> np.ndarray:
    eig = np.zeros((num_kpts, num_bands), dtype=float)
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        b, k, e = ln.split()[:3]
        bi = int(b) - 1
        ki = int(k) - 1
        eig[ki, bi] = float(e)
    return eig


def reciprocal_2d(v1: np.ndarray, v2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Build 2x2 matrix with columns v1_xy, v2_xy
    L = np.column_stack([v1[:2], v2[:2]])
    B = 2.0 * math.pi * np.linalg.inv(L).T
    b1 = B[:, 0]
    b2 = B[:, 1]
    return b1, b2


def fft_laplacian_2d(f: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    nx, ny = f.shape
    b1, b2 = reciprocal_2d(v1, v2)

    m1 = np.fft.fftfreq(nx) * nx
    m2 = np.fft.fftfreq(ny) * ny
    kx = m1[:, None] * b1[0] + m2[None, :] * b2[0]
    ky = m1[:, None] * b1[1] + m2[None, :] * b2[1]
    k2 = kx ** 2 + ky ** 2

    F = np.fft.fft2(f)
    lap = np.fft.ifft2(-k2 * F)
    return lap


def shift_periodic_fft(f: np.ndarray, shift_frac: Tuple[float, float], v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    nx, ny = f.shape
    b1, b2 = reciprocal_2d(v1, v2)
    s1, s2 = shift_frac

    m1 = np.fft.fftfreq(nx) * nx
    m2 = np.fft.fftfreq(ny) * ny
    # Phase for translation by s1*v1 + s2*v2
    phase = np.exp(-2j * math.pi * (m1[:, None] * s1 + m2[None, :] * s2))
    F = np.fft.fft2(f)
    return np.fft.ifft2(F * phase)


def build_potential(nx: int, ny: int, origin: np.ndarray, v1: np.ndarray, v2: np.ndarray, kL: float, V0: float, gap: float) -> np.ndarray:
    # Coordinates on grid: r = origin + (i/nx) v1 + (j/ny) v2
    u = np.arange(nx, dtype=float) / nx
    v = np.arange(ny, dtype=float) / ny
    x = origin[0] + u[:, None] * v1[0] + v[None, :] * v2[0]
    y = origin[1] + u[:, None] * v1[1] + v[None, :] * v2[1]

    c = 0.0 if V0 == 0.0 else gap / (4.0 * V0)
    V = -V0 * (np.cos(kL * x) ** 2 + np.cos(kL * y) ** 2 + 2.0 * c * np.cos(kL * x) * np.cos(kL * y))
    return V


def build_potential_from_lattice(nx: int, ny: int, nz: int, real_lattice: np.ndarray, kL: float, V0: float, gap: float) -> np.ndarray:
    ix = np.arange(nx, dtype=float)
    iy = np.arange(ny, dtype=float)
    iz = np.arange(nz, dtype=float)
    fx = ix / nx
    fy = iy / ny
    fz = iz / nz
    a1, a2, a3 = real_lattice
    x = fx[:, None, None] * a1[0] + fy[None, :, None] * a2[0] + fz[None, None, :] * a3[0]
    y = fx[:, None, None] * a1[1] + fy[None, :, None] * a2[1] + fz[None, None, :] * a3[1]
    c = 0.0 if V0 == 0.0 else gap / (4.0 * V0)
    return -V0 * (np.cos(kL * x) ** 2 + np.cos(kL * y) ** 2 + 2.0 * c * np.cos(kL * x) * np.cos(kL * y))


def apply_hk_to_unk(u_grid: np.ndarray, k_cart: np.ndarray, B: np.ndarray, kL: float, V_grid: np.ndarray) -> np.ndarray:
    nx, ny, nz = u_grid.shape
    m1 = np.fft.fftfreq(nx) * nx
    m2 = np.fft.fftfreq(ny) * ny
    m3 = np.fft.fftfreq(nz) * nz
    g1 = m1[:, None, None]
    g2 = m2[None, :, None]
    g3 = m3[None, None, :]
    Gx = g1 * B[0, 0] + g2 * B[0, 1] + g3 * B[0, 2]
    Gy = g1 * B[1, 0] + g2 * B[1, 1] + g3 * B[1, 2]
    Gz = g1 * B[2, 0] + g2 * B[2, 1] + g3 * B[2, 2]

    kx, ky, kz = k_cart
    k2 = (kx + Gx) ** 2 + (ky + Gy) ** 2 + (kz + Gz) ** 2

    uG = np.fft.fftn(u_grid)
    Tu = np.fft.ifftn((k2 / (kL ** 2)) * uG)
    return Tu + V_grid * u_grid


def coeffs_in_grid_basis(vec: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> Tuple[float, float]:
    L = np.column_stack([v1[:2], v2[:2]])
    coeffs = np.linalg.solve(L, vec[:2])
    return float(coeffs[0]), float(coeffs[1])


def _print_projection_symmetry_diagnostics(
    chk: Dict[str, Any],
    R_list: List[Tuple[int, int, int]],
    method: str,
) -> None:
    """Diagnose symmetry consistency for projections/U(k) under x -> -x."""
    A = chk["real_lattice"]
    B = chk["recip_lattice"]
    a1 = A[0, :2]
    a2 = A[1, :2]
    print("[diag] real-space lattice (a1,a2):")
    print(f"[diag] a1 = ({a1[0]:.6f}, {a1[1]:.6f})")
    print(f"[diag] a2 = ({a2[0]:.6f}, {a2[1]:.6f})")

    # Expected projector centers for checkerboard: A=(0,0), B=(a1+a2)/2
    cA = np.array([0.0, 0.0])
    cB = 0.5 * (a1 + a2)
    print("[diag] expected projector centers (from construction):")
    print(f"[diag] A = ({cA[0]:.6f}, {cA[1]:.6f})")
    print(f"[diag] B = ({cB[0]:.6f}, {cB[1]:.6f})")

    # Check x -> -x mapping for these centers (modulo lattice vectors)
    def _wrap_to_cell(r: np.ndarray) -> np.ndarray:
        A2 = A[:2, :2]
        A2_inv = np.linalg.inv(A2)
        s = r @ A2_inv
        s -= np.round(s)
        return s @ A2

    cA_m = np.array([-cA[0], cA[1]])
    cB_m = np.array([-cB[0], cB[1]])
    cA_m_wrap = _wrap_to_cell(cA_m)
    cB_m_wrap = _wrap_to_cell(cB_m)
    print("[diag] x->-x mapped centers, wrapped into cell:")
    print(f"[diag] A -> ({cA_m_wrap[0]:.6f}, {cA_m_wrap[1]:.6f})")
    print(f"[diag] B -> ({cB_m_wrap[0]:.6f}, {cB_m_wrap[1]:.6f})")

    print("[diag] real-space displacements A->B(R):")
    a3 = A[2, :2]
    disp_map: Dict[Tuple[int, int, int], np.ndarray] = {}
    for R in R_list:
        Rvec = R[0] * a1 + R[1] * a2 + R[2] * a3
        d = cB + Rvec - cA
        disp_map[R] = d
        print(f"[diag] R={R}: Δr = ({d[0]:.6f}, {d[1]:.6f})")

    def _phase_for_n(delta: np.ndarray, n: int) -> complex:
        return np.exp(1j * n * delta[0])

    if (0, 0, 0) in disp_map and (-1, -1, 0) in disp_map:
        delta = disp_map[(-1, -1, 0)] - disp_map[(0, 0, 0)]
        print(f"[diag] Δr between R=(0,0,0) and R=(-1,-1,0): ({delta[0]:.6f}, {delta[1]:.6f})")
        if method in ("cosx", "sinx"):
            ph = _phase_for_n(delta, 1)
            print(f"[diag] phase exp(i*1*Δx) = {ph.real:.6f} + i*{ph.imag:.6f}")
        elif method in ("cos2x", "sin2x"):
            ph = _phase_for_n(delta, 2)
            print(f"[diag] phase exp(i*2*Δx) = {ph.real:.6f} + i*{ph.imag:.6f}")
        elif method == "cos4x":
            ph = _phase_for_n(delta, 4)
            print(f"[diag] phase exp(i*4*Δx) = {ph.real:.6f} + i*{ph.imag:.6f}")
        elif method == "cos2xcos2y":
            phx = _phase_for_n(delta, 2)
            phy = np.exp(1j * 2 * delta[1])
            print(f"[diag] phase exp(i*2*Δx) = {phx.real:.6f} + i*{phx.imag:.6f}")
            print(f"[diag] phase exp(i*2*Δy) = {phy.real:.6f} + i*{phy.imag:.6f}")

    kpts = chk["kpt_latt"]
    num_kpts = chk["num_kpts"]
    B_inv = np.linalg.inv(B)
    k_cart = kpts @ B
    tol = 1e-6
    matched = 0
    max_k_err = 0.0
    for ik in range(num_kpts):
        kc = k_cart[ik]
        kc_m = np.array([-kc[0], kc[1], kc[2]])
        kf_m = kc_m @ B_inv
        kf_m = kf_m - np.floor(kf_m)
        diffs = kpts - kf_m[None, :]
        diffs -= np.round(diffs)
        dnorm = np.linalg.norm(diffs, axis=1)
        j = int(np.argmin(dnorm))
        max_k_err = max(max_k_err, float(dnorm[j]))
        if dnorm[j] < tol:
            matched += 1
    print(f"[diag] k-point symmetry pairing under x->-x: {matched}/{num_kpts} matched (max frac diff {max_k_err:.3e})")

    U = chk.get("u_matrix")
    num_bands = chk["num_bands"]
    num_wann = chk["num_wann"]
    if U is None:
        print("[diag] no U matrix in chk.chk.fmt; cannot test projector symmetry.")
        return
    if num_bands == num_wann:
        print("[diag] num_bands == num_wann: U(k) is unitary; projector check is trivial.")
        return

    P = np.zeros((num_kpts, num_bands, num_bands), dtype=complex)
    for ik in range(num_kpts):
        Uik = U[:, :, ik]
        P[ik] = Uik @ Uik.conj().T

    max_proj_diff = 0.0
    for ik in range(num_kpts):
        kc = k_cart[ik]
        kc_m = np.array([-kc[0], kc[1], kc[2]])
        kf_m = kc_m @ B_inv
        kf_m = kf_m - np.floor(kf_m)
        diffs = kpts - kf_m[None, :]
        diffs -= np.round(diffs)
        dnorm = np.linalg.norm(diffs, axis=1)
        j = int(np.argmin(dnorm))
        if dnorm[j] < tol:
            dP = np.linalg.norm(P[ik] - P[j])
            if dP > max_proj_diff:
                max_proj_diff = float(dP)
    print(f"[diag] max ||P(k)-P(k_sym)||_F = {max_proj_diff:.3e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute hopping parameters.")
    ap.add_argument(
        "--method",
        choices=[
            "wannier90",
            "wannier90_unk",
            "xsf",
            "cos2x",
            "cos2xcos2y",
            "sin2x",
            "sinx",
            "cosx",
            "cos4x",
        ],
        default="wannier90",
    )

    # Wannier90 method inputs
    ap.add_argument("--chk", type=Path, default=Path("chk.chk.fmt"))
    ap.add_argument("--eig", type=Path, default=Path("chk.eig"))
    ap.add_argument("--m", type=int, default=1, help="Wannier index m (1-based)")
    ap.add_argument("--n", type=int, default=2, help="Wannier index n (1-based)")

    # XSF real-space method inputs
    ap.add_argument("--w1", type=Path, default=Path("chk_00001.xsf"))
    ap.add_argument("--w2", type=Path, default=Path("chk_00002.xsf"))
    ap.add_argument("--kL", type=float, default=1.0)
    ap.add_argument("--V0", type=float, default=7.0)
    ap.add_argument("--theta", type=float, default=None, help="optical-lattice phase in radians")
    ap.add_argument("--gap", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--Gmax", type=int, default=15)
    ap.add_argument("--Lz", type=float, default=30.0)

    ap.add_argument("--R", nargs=3, type=int, action="append", help="R vector in a1,a2,a3 units (repeatable)")
    ap.add_argument(
        "--diagnose",
        action="store_true",
        help="Print symmetry diagnostics for projections and k-point pairing",
    )
    args = ap.parse_args()
    if args.theta is None:
        if args.gap is None:
            args.theta = 0.45 * math.pi
        else:
            x = args.gap / (4.0 * args.V0)
            if x < -1.0 - 1e-12 or x > 1.0 + 1e-12:
                raise SystemExit("Invalid contrast: must satisfy |contrast| <= 4*V0")
            args.theta = math.acos(max(-1.0, min(1.0, x)))
    potential_contrast = 4.0 * args.V0 * math.cos(args.theta)

    if args.method in ("wannier90_unk", "cos2x", "cos2xcos2y", "sin2x", "sinx", "cosx", "cos4x"):
        print(f"UNK files present: {'yes' if unk_available() else 'no'}")

    # Default NN list for A->B in this checkerboard cell
    if args.R is None:
        R_list = [(0, 0, 0), (0, -1, 0), (-1, 0, 0), (-1, -1, 0)]
    else:
        R_list = [tuple(r) for r in args.R]

    if args.diagnose:
        chk = read_chk_fmt(args.chk)
        _print_projection_symmetry_diagnostics(chk, R_list, args.method)

    if args.method == "wannier90":
        chk = read_chk_fmt(args.chk)
        eig = read_eig(args.eig, chk["num_bands"], chk["num_kpts"])

        u = chk["u_matrix"]
        num_kpts = chk["num_kpts"]
        num_wann = chk["num_wann"]
        num_bands = chk["num_bands"]

        # Build eigval2 exactly as in Wannier90
        eigval2 = np.zeros((num_wann, num_kpts), dtype=float)
        if chk["have_disentangled"]:
            u_opt = chk["u_matrix_opt"]
            lwindow = chk["lwindow"]
            ndimwin = chk["ndimwin"]
            if u_opt is None or lwindow is None or ndimwin is None:
                raise ValueError("Disentangled checkpoint missing u_matrix_opt/lwindow/ndimwin")

            eigval_opt = np.zeros((num_bands, num_kpts), dtype=float)
            for ik in range(num_kpts):
                counter = 0
                for j in range(num_bands):
                    if lwindow[j, ik]:
                        eigval_opt[counter, ik] = eig[ik, j]
                        counter += 1

            for ik in range(num_kpts):
                for j in range(num_wann):
                    s = 0.0
                    for m in range(ndimwin[ik]):
                        s += eigval_opt[m, ik] * (u_opt[m, j, ik].conj() * u_opt[m, j, ik]).real
                    eigval2[j, ik] = s
        else:
            eigval2[:, :] = eig[:, :num_wann].T

        # H_wann(k) = U† diag(eigval2) U
        hk = np.empty((num_kpts, num_wann, num_wann), dtype=complex)
        for ik in range(num_kpts):
            e = np.diag(eigval2[:, ik])
            uik = u[:, :, ik]
            hk[ik] = uik.conj().T @ e @ uik

        kpts = chk["kpt_latt"]
        nk = num_kpts
        m_idx = args.m - 1
        n_idx = args.n - 1

        for R in R_list:
            phase = np.exp(-2j * math.pi * (kpts @ np.array(R, dtype=float)))
            hR = np.sum(phase[:, None, None] * hk, axis=0) / nk
            val = hR[m_idx, n_idx]
            print(f"R={R}: H[{args.m},{args.n}] = {val.real:.8f} + i*{val.imag:.8e}")
        return

    if args.method == "wannier90_unk":
        chk = read_chk_fmt(args.chk)
        kpts = chk["kpt_latt"]
        num_kpts = chk["num_kpts"]
        num_wann = chk["num_wann"]
        num_bands = chk["num_bands"]

        unk0 = Path(f"UNK{1:05d}.1")
        print(f"UNK files present: {'yes' if unk0.exists() else 'no'}")
        if not unk0.exists():
            raise ValueError("UNK files not found; cannot use wannier90_unk method")

        nx, ny, nz, _kidx, _data0 = read_unk(unk0, num_bands)
        V_grid = build_potential_from_lattice(nx, ny, nz, chk["real_lattice"], args.kL, args.V0, potential_contrast)
        area = abs(np.linalg.det(chk["real_lattice"][:2, :2]))
        dV = area / (nx * ny)
        B = chk["recip_lattice"]

        hk = np.zeros((num_kpts, num_wann, num_wann), dtype=complex)
        for ik in range(1, num_kpts + 1):
            nx2, ny2, nz2, _kidx, data = read_unk(Path(f"UNK{ik:05d}.1"), num_bands)
            if (nx2, ny2, nz2) != (nx, ny, nz):
                raise ValueError("UNK grid mismatch across k-points")

            # Build H(k) in band basis from UNK data
            Hk_band = np.zeros((num_bands, num_bands), dtype=complex)
            k_cart = kpts[ik - 1] @ B
            Umat = data  # shape (num_bands, ngrid) in npoint order
            for n in range(num_bands):
                u_n = data[n].reshape((nx, ny, nz), order="F")
                Hu_n = apply_hk_to_unk(u_n, k_cart, B, args.kL, V_grid)
                Hu_vec = Hu_n.reshape(-1, order="F")
                Hk_band[:, n] = Umat.conj() @ Hu_vec * dV

            if chk["have_disentangled"]:
                lwindow = chk["lwindow"]
                ndimwin = chk["ndimwin"]
                u_opt = chk["u_matrix_opt"]
                if lwindow is None or ndimwin is None or u_opt is None:
                    raise ValueError("Disentangled checkpoint missing lwindow/ndimwin/U_matrix_opt")
                idx = [i for i in range(num_bands) if lwindow[i, ik - 1]]
                if len(idx) != ndimwin[ik - 1]:
                    raise ValueError("lwindow/ndimwin mismatch")
                Hk_win = Hk_band[np.ix_(idx, idx)]
                uo = u_opt[: len(idx), :, ik - 1]
                Hopt = uo.conj().T @ Hk_win @ uo
            else:
                Hopt = Hk_band[:num_wann, :num_wann]

            U = chk["u_matrix"][:, :, ik - 1]
            hk[ik - 1] = U.conj().T @ Hopt @ U

        for R in R_list:
            phase = np.exp(-2j * math.pi * (kpts @ np.array(R, dtype=float)))
            hR = np.sum(phase[:, None, None] * hk, axis=0) / num_kpts
            val = hR[args.m - 1, args.n - 1]
            print(f"R={R}: H[{args.m},{args.n}] = {val.real:.8f} + i*{val.imag:.8e}")
        return

    if args.method in ("cos2x", "cos2xcos2y", "sin2x", "sinx", "cosx", "cos4x"):
        chk = read_chk_fmt(args.chk)
        kpts = chk["kpt_latt"]
        num_kpts = chk["num_kpts"]
        num_wann = chk["num_wann"]
        num_bands = chk["num_bands"]

        unk0 = Path(f"UNK{1:05d}.1")
        if unk0.exists():
            print("Using UNK files for operator matrix elements.")
            # Use UNK files (consistent with mmn/amn gauge)
            nx, ny, nz, _kidx, data0 = read_unk(unk0, num_bands)
            if args.method == "cos2x":
                Ogrid = operator_grid_cos2x(nx, ny, nz, chk["real_lattice"])
                label = "cos(2x)"
            elif args.method == "cos2xcos2y":
                Ogrid = operator_grid_cos2xcos2y(nx, ny, nz, chk["real_lattice"])
                label = "cos(2x)cos(2y)"
            elif args.method == "sin2x":
                Ogrid = operator_grid_sin2x(nx, ny, nz, chk["real_lattice"])
                label = "sin(2x)"
            elif args.method == "sinx":
                Ogrid = operator_grid_sinx(nx, ny, nz, chk["real_lattice"])
                label = "sin(x)"
            elif args.method == "cosx":
                Ogrid = operator_grid_cosx(nx, ny, nz, chk["real_lattice"])
                label = "cos(x)"
            else:
                Ogrid = operator_grid_cos4x(nx, ny, nz, chk["real_lattice"])
                label = "cos(4x)"
            Ovec = Ogrid.reshape(-1, order="F")
            area = abs(np.linalg.det(chk["real_lattice"][:2, :2]))
            dV = area / (nx * ny)

            Owk = np.zeros((num_kpts, num_wann, num_wann), dtype=complex)
            for ik in range(1, num_kpts + 1):
                nx2, ny2, nz2, _kidx, data = read_unk(Path(f"UNK{ik:05d}.1"), num_bands)
                if (nx2, ny2, nz2) != (nx, ny, nz):
                    raise ValueError("UNK grid mismatch across k-points")

                W = data  # shape (num_bands, ngrid)
                WO = W * Ovec
                Ok = WO @ W.conj().T * dV  # (num_bands, num_bands)

                if chk["have_disentangled"]:
                    lwindow = chk["lwindow"]
                    ndimwin = chk["ndimwin"]
                    u_opt = chk["u_matrix_opt"]
                    if lwindow is None or ndimwin is None or u_opt is None:
                        raise ValueError("Disentangled checkpoint missing lwindow/ndimwin/U_matrix_opt")
                    idx = [i for i in range(num_bands) if lwindow[i, ik - 1]]
                    if len(idx) != ndimwin[ik - 1]:
                        raise ValueError("lwindow/ndimwin mismatch")
                    Ok_win = Ok[np.ix_(idx, idx)]
                    uo = u_opt[: len(idx), :, ik - 1]
                    Oopt = uo.conj().T @ Ok_win @ uo
                else:
                    Oopt = Ok[:num_wann, :num_wann]

                U = chk["u_matrix"][:, :, ik - 1]
                Owk[ik - 1] = U.conj().T @ Oopt @ U

            for R in R_list:
                phase = np.exp(-2j * math.pi * (kpts @ np.array(R, dtype=float)))
                OR = np.sum(phase[:, None, None] * Owk, axis=0) / num_kpts
                val = OR[args.m - 1, args.n - 1]
                print(f"R={R}: <w{args.m}|{label}|w{args.n}(R)> = {val.real:.8f} + i*{val.imag:.8e}")
            return

        # Fallback to plane-wave reconstruction if UNK files are missing
        print("Using plane-wave fallback (UNK files missing).")
        A, B = lattice_vectors_from_params(args.kL, args.Lz)
        if args.method == "cos2x":
            q_list = [(np.array([2.0, 0.0, 0.0], dtype=float), 0.5, 0.5)]
            label = "cos(2x)"
        elif args.method == "cos2xcos2y":
            q_list = [
                (np.array([2.0, 2.0, 0.0], dtype=float), 0.25, 0.25),
                (np.array([2.0, -2.0, 0.0], dtype=float), 0.25, 0.25),
            ]
            label = "cos(2x)cos(2y)"
        elif args.method == "sin2x":
            q_list = [(np.array([2.0, 0.0, 0.0], dtype=float), -0.5j, 0.5j)]
            label = "sin(2x)"
        elif args.method == "sinx":
            q_list = [(np.array([1.0, 0.0, 0.0], dtype=float), -0.5j, 0.5j)]
            label = "sin(x)"
        elif args.method == "cosx":
            q_list = [(np.array([1.0, 0.0, 0.0], dtype=float), 0.5, 0.5)]
            label = "cos(x)"
        else:
            q_list = [(np.array([4.0, 0.0, 0.0], dtype=float), 0.5, 0.5)]
            label = "cos(4x)"

        G_int, G_idx = pw_basis(args.Gmax)
        Vdiff = fourier_coeffs_checkerboard(args.V0, potential_contrast)
        Ogg = np.zeros((G_int.shape[0], G_int.shape[0]), dtype=complex)
        for q, cpos, cneg in q_list:
            g_frac = np.linalg.solve(B, q)
            g_int = tuple(int(round(x)) for x in g_frac)
            if np.linalg.norm(np.array(g_int, dtype=float) - g_frac) > 1e-6:
                raise ValueError("Operator is not commensurate with the lattice for the given kL")
            Ogg += harmonic_operator_gg(G_int, G_idx, g_int, cpos, cneg)

        Ok = np.empty((num_kpts, num_bands, num_bands), dtype=complex)
        for ik in range(num_kpts):
            k_cart = kpts[ik] @ B
            Hk = build_Hk(k_cart, G_int, B, Vdiff, args.kL)
            w, v = np.linalg.eigh(Hk)
            v = v[:, :num_bands]
            Ok[ik] = v.conj().T @ Ogg @ v

        if chk["have_disentangled"]:
            u_opt = chk["u_matrix_opt"]
            if u_opt is None:
                raise ValueError("Disentangled checkpoint missing U_matrix_opt")
            Oopt = np.empty((num_kpts, num_wann, num_wann), dtype=complex)
            for ik in range(num_kpts):
                uo = u_opt[:, :, ik]
                Oopt[ik] = uo.conj().T @ Ok[ik] @ uo
        else:
            Oopt = Ok[:, :num_wann, :num_wann]

        U = chk["u_matrix"]
        Owk = np.empty((num_kpts, num_wann, num_wann), dtype=complex)
        for ik in range(num_kpts):
            uik = U[:, :, ik]
            Owk[ik] = uik.conj().T @ Oopt[ik] @ uik

        for R in R_list:
            phase = np.exp(-2j * math.pi * (kpts @ np.array(R, dtype=float)))
            OR = np.sum(phase[:, None, None] * Owk, axis=0) / num_kpts
            val = OR[args.m - 1, args.n - 1]
            print(f"R={R}: <w{args.m}|{label}|w{args.n}(R)> = {val.real:.8f} + i*{val.imag:.8e}")
        return

    # ----- XSF real-space method (optional) -----
    xsf1 = read_xsf(args.w1)
    xsf2 = read_xsf(args.w2)

    if xsf1["dims"] != xsf2["dims"]:
        raise ValueError("Grid dimensions of w1 and w2 do not match")

    nx, ny, nz = xsf1["dims"]
    if nz != 1:
        raise ValueError("This script currently expects nz=1 in the XSF grid")

    primvec = xsf1["primvec"]
    v1, v2, v3 = xsf1["grid_vecs"]
    origin = xsf1["origin"]

    w1 = xsf1["data"][:, :, 0]
    w2 = xsf2["data"][:, :, 0]

    area = abs(np.linalg.det(np.column_stack([v1[:2], v2[:2]])))
    dA = area / (nx * ny)
    V = build_potential(nx, ny, origin, v1, v2, args.kL, args.V0, potential_contrast)

    n1 = np.sum(np.abs(w1) ** 2) * dA
    n2 = np.sum(np.abs(w2) ** 2) * dA
    print(f"norm w1 = {n1:.6f}, norm w2 = {n2:.6f}")

    for R in R_list:
        Rvec = R[0] * primvec[0] + R[1] * primvec[1] + R[2] * primvec[2]
        s1, s2 = coeffs_in_grid_basis(Rvec, v1, v2)
        w2R = shift_periodic_fft(w2, (s1, s2), v1, v2)

        lap = fft_laplacian_2d(w2R, v1, v2)
        kinetic = -lap / (args.kL ** 2)
        Hw2 = kinetic + V * w2R

        t = np.sum(np.conj(w1) * Hw2) * dA
        print(f"R={R}: hopping = {t.real:.8f} + i*{t.imag:.8e}")


if __name__ == "__main__":
    main()
