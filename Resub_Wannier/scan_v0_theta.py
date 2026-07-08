#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

R_LIST = [(0, 0, 0), (0, -1, 0), (-1, 0, 0), (-1, -1, 0)]


def run(cmd: List[str], cwd: Path) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n"
            f"cwd: {cwd}\n"
            f"stdout:\n{res.stdout}\n"
            f"stderr:\n{res.stderr}"
        )
    return res.stdout


def parse_method_output(text: str) -> Dict[Tuple[int, int, int], complex]:
    out: Dict[Tuple[int, int, int], complex] = {}
    for line in text.splitlines():
        m = re.search(
            r"R=\(([-\d]+),\s*([-\d]+),\s*([-\d]+)\):.*?=\s*([-\d\.eE]+)\s*\+\s*i\*([-\d\.eE]+)",
            line,
        )
        if not m:
            continue
        R = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        re_val = float(m.group(4))
        im_val = float(m.group(5))
        out[R] = re_val + 1j * im_val
    return out


def parse_tight_binding_band_gap(hr_path: Path) -> float:
    h11 = None
    h22 = None
    with hr_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 7:
                continue
            try:
                r1, r2, r3, m, n = (int(parts[i]) for i in range(5))
                re_val = float(parts[5])
            except ValueError:
                continue
            if (r1, r2, r3) == (0, 0, 0) and m == 1 and n == 1:
                h11 = re_val
            elif (r1, r2, r3) == (0, 0, 0) and m == 2 and n == 2:
                h22 = re_val

    if h11 is None or h22 is None:
        raise ValueError(f"Could not find onsite H_11 and H_22 in {hr_path}")
    return abs(h11 - h22)


def assert_close(a: complex, b: complex, tol: float, label: str) -> None:
    if abs(a - b) > tol:
        raise ValueError(f"{label} mismatch: {a} vs {b} (|Δ|={abs(a-b)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--V0", type=float, default=10.53)
    ap.add_argument("--theta_min", type=float, default=0.43 * math.pi, help="theta lower bound in radians")
    ap.add_argument("--theta_max", type=float, default=0.50 * math.pi, help="theta upper bound in radians")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", default="chk")
    ap.add_argument("--num_bands", type=int, default=2)
    ap.add_argument("--kL", type=float, default=1.0)
    ap.add_argument("--Gmax", type=int, default=15)
    ap.add_argument("--Lz", type=float, default=30.0)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument(
        "--phase_sign",
        type=int,
        choices=[-1, 1],
        default=-1,
        help="Sign in exp(i * phase_sign * arg(t)); default makes t_r real",
    )
    ap.add_argument("--keep_going", action="store_true", help="Continue on check failures")
    ap.add_argument("--ignore_pair_checks", action="store_true", help="Do not fail or skip on pair mismatches")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent

    theta_values = [float(theta) for theta in np.linspace(args.theta_min, args.theta_max, args.n)]
    default_base = repo / f"scan_v0_{args.V0:.2f}_theta_{args.theta_min:.6f}_{args.theta_max:.6f}"

    base = Path(args.outdir) if args.outdir else default_base
    base.mkdir(parents=True, exist_ok=True)

    results = []

    failures: List[str] = []
    warnings: List[str] = []
    for theta in theta_values:
        tag = f"theta_{theta:.6f}"
        work = base / tag
        work.mkdir(parents=True, exist_ok=True)

        try:
            # 1) generate files
            run(
                [
                    "python",
                    str(repo / "checkerboard_seedgen.py"),
                    "--V0",
                    f"{args.V0}",
                    "--theta",
                    f"{theta}",
                    "--num_bands",
                    f"{args.num_bands}",
                    "--step",
                    "4",
                    "--z_neighbors_identity",
                    "--wannier_plot",
                    "--wannier_plot_list",
                    "1-2",
                    "--wannier_plot_supercell",
                    "2",
                    "2",
                    "1",
                ],
                cwd=work,
            )
            run([str(repo / "wannier90.x"), args.seed], cwd=work)
            run([str(repo / "w90chk2chk.x"), "-u2f", args.seed], cwd=work)
            E_g = parse_tight_binding_band_gap(work / f"{args.seed}_hr.dat")

            # 1b) per-theta plots: WF slices from generated XSF files
            try:
                run(
                    [
                        "python",
                        str(repo / "utility" / "plot_wannier_slice.py"),
                        f"{args.seed}_00001.xsf",
                        "--out",
                        "wf01_slice.png",
                        "--z-index",
                        "0",
                    ],
                    cwd=work,
                )
                run(
                    [
                        "python",
                        str(repo / "utility" / "plot_wannier_slice.py"),
                        f"{args.seed}_00002.xsf",
                        "--out",
                        "wf02_slice.png",
                        "--z-index",
                        "0",
                    ],
                    cwd=work,
                )
            except Exception as exc:
                warnings.append(f"theta {theta:.6f}: WF plotting failed: {exc}")

            # 1c) per-theta checkerboard band-structure plot (first 4 bands)
            # Run from repo root so Python can import checkerboard_seedgen.
            try:
                run(
                    [
                        "python",
                        "-m",
                        "tests.test_checkerboard_seedgen_plane_wave",
                        "--bands",
                        "--V0",
                        f"{args.V0}",
                        "--thetas",
                        f"{theta}",
                        "--num_bands",
                        "4",
                        "--Gmax",
                        f"{args.Gmax}",
                        "--kL",
                        f"{args.kL}",
                        "--Lz",
                        f"{args.Lz}",
                        "--nseg",
                        "40",
                        "--plot",
                        "--outdir",
                        str(work),
                    ],
                    cwd=repo,
                )
            except Exception as exc:
                warnings.append(f"theta {theta:.6f}: checkerboard bands plotting failed: {exc}")

            # 2) hopping (wannier90_unk)
            out_unk = run(
                [
                    "python",
                    str(repo / "wannier_nn_hopping_from_xsf.py"),
                    "--method",
                    "wannier90_unk",
                    "--chk",
                    f"{args.seed}.chk.fmt",
                    "--V0",
                    f"{args.V0}",
                    "--theta",
                    f"{theta}",
                    "--kL",
                    f"{args.kL}",
                    "--Lz",
                    f"{args.Lz}",
                    "--m",
                    "1",
                    "--n",
                    "2",
                ],
                cwd=work,
            )
            h_unk = parse_method_output(out_unk)
            try:
                assert_close(h_unk[R_LIST[0]], h_unk[R_LIST[1]], args.tol, "t_r pair 1")
                assert_close(h_unk[R_LIST[0]], h_unk[R_LIST[2]], args.tol, "t_r pair 2")
                assert_close(h_unk[R_LIST[0]], h_unk[R_LIST[3]], args.tol, "t_r pair 3")
            except Exception as exc:
                if args.ignore_pair_checks:
                    warnings.append(f"theta {theta:.6f}: hopping pair mismatch: {exc}")
                else:
                    raise

            out_w90 = run(
                [
                    "python",
                    str(repo / "wannier_nn_hopping_from_xsf.py"),
                    "--method",
                    "wannier90",
                    "--chk",
                    f"{args.seed}.chk.fmt",
                    "--eig",
                    f"{args.seed}.eig",
                    "--m",
                    "1",
                    "--n",
                    "2",
                ],
                cwd=work,
            )
            h_w90 = parse_method_output(out_w90)
            try:
                for R in R_LIST:
                    assert_close(h_unk[R], h_w90[R], args.tol, f"t_r vs w90 {R}")
            except Exception as exc:
                if args.ignore_pair_checks:
                    warnings.append(f"theta {theta:.6f}: hopping vs w90 mismatch: {exc}")
                else:
                    raise

            t = h_unk[(0, 0, 0)]
            alpha = math.atan2(t.imag, t.real)
            t_r = t * np.exp(1j * args.phase_sign * alpha)

            # 3) cos2x overlaps
            out_cos = run(
                [
                    "python",
                    str(repo / "wannier_nn_hopping_from_xsf.py"),
                    "--method",
                    "cos2x",
                    "--chk",
                    f"{args.seed}.chk.fmt",
                    "--V0",
                    f"{args.V0}",
                    "--theta",
                    f"{theta}",
                    "--kL",
                    f"{args.kL}",
                    "--Lz",
                    f"{args.Lz}",
                    "--m",
                    "1",
                    "--n",
                    "2",
                ],
                cwd=work,
            )
            jcos = parse_method_output(out_cos)
            try:
                assert_close(jcos[(0, 0, 0)], jcos[(-1, -1, 0)], args.tol, "Jcos pair x")
                assert_close(jcos[(0, -1, 0)], jcos[(-1, 0, 0)], args.tol, "Jcos pair y")
            except Exception as exc:
                if args.ignore_pair_checks:
                    warnings.append(f"theta {theta:.6f}: Jcos pair mismatch: {exc}")
                else:
                    raise
            Jcos_rx = jcos[(0, 0, 0)] * np.exp(1j * args.phase_sign * alpha)
            Jcos_ry = jcos[(0, -1, 0)] * np.exp(1j * args.phase_sign * alpha)

            results.append(
                {
                    "V0": args.V0,
                    "theta": theta,
                    "E_g": E_g,
                    "t_r": t_r,
                    "Jcos_rx": Jcos_rx,
                    "Jcos_ry": Jcos_ry,
                }
            )
        except Exception as exc:
            msg = f"theta {theta:.6f} failed: {exc}"
            if args.keep_going:
                failures.append(msg)
                continue
            raise

    csv_path = base / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "V0",
                "theta",
                "E_g",
                "t_r_re",
                "t_r_im",
                "Jcos_rx_re",
                "Jcos_rx_im",
                "Jcos_ry_re",
                "Jcos_ry_im",
            ]
        )
        for row in results:
            w.writerow(
                [
                    row["V0"],
                    row["theta"],
                    row["E_g"],
                    row["t_r"].real,
                    row["t_r"].imag,
                    row["Jcos_rx"].real,
                    row["Jcos_rx"].imag,
                    row["Jcos_ry"].real,
                    row["Jcos_ry"].imag,
                ]
            )

    if failures:
        (base / "failures.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
    if warnings:
        (base / "warnings.txt").write_text("\n".join(warnings) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
