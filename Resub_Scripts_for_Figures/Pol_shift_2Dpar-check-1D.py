#!/usr/bin/env python3
"""
Fig.(3) Single-plot version of the checkerboard/2D-parabolic/1D-parabolic polariton-shift comparison.

Only output plot:
    x = g/E_g,                 0 < g/E_g < 0.02
    y = delta omega_P/omega_0, 0 < delta omega_P/omega_0 < 0.011
with omega_0 = E_g, normal (linear) scale.

This script replaces the old script Del_down.py of the first submission.
"""

import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipk

# Set the working directory to the current file's location
try:
    dir_path = os.path.abspath(os.path.dirname(__file__))
    os.chdir(dir_path)
except NameError:
    dir_path = os.getcwd()

# Plot fonts
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "cm"


def _fmt_param(val: float, ndigits: int = 4) -> str:
    s = f"{val:.{ndigits}g}"
    return s.replace(".", "p").replace("-", "m")


def parse_args():
    p = argparse.ArgumentParser(
        description="Single styled plot: polariton shift, checkerboard vs 2D parabolic vs 1D parabolic/TB."
    )

    # Physical inputs.
    p.add_argument("--E_R_kHz", type=float, default=73.6, help="E_R in kHz")
    p.add_argument("--kappa_kHz", type=float, default=77.0, help="kappa in kHz")
    p.add_argument(
        "--W_over_ER",
        type=float,
        default=None,
        help="Shared single-particle bandwidth W/E_R, using the Sec. IV convention. Set W/E_g=0.3.",
    )

    # Numerical controls.
    p.add_argument("--Nx", type=int, default=8000, help="x-grid points for KK integral")
    p.add_argument("--Neps", type=int, default=160, help="epsilon grid size")
    p.add_argument(
        "--eps_max_frac",
        type=float,
        default=0.99,
        help="epsilon max as fraction of E_g",
    )
    p.add_argument("--Ng", type=int, default=160, help="number of g points")
    p.add_argument(
        "--g_over_Eg_min",
        type=float,
        default=1.0e-7,
        help="small positive lower endpoint for g/E_g",
    )
    p.add_argument(
        "--g_over_Eg_max",
        type=float,
        default=0.02,
        help="upper endpoint for g/E_g",
    )
    p.add_argument("--out_prefix", type=str, default="", help="optional output prefix")
    p.add_argument("--no_show", action="store_true", help="save without opening the plot window")
    return p.parse_args()


args = parse_args()

# ------------------------------------------------------------
# Inputs in kHz units. omega_0 is fixed to E_g.
# ------------------------------------------------------------
E_R = float(args.E_R_kHz)
kappa = float(args.kappa_kHz)
Eg = 2.0 * kappa
omega0 = Eg
# Default W/E_g = 0.3 for all three models.
# Sec. IV convention: W is the single-particle bandwidth.
# Hence each vertical interband continuum spans E_g <= omega <= E_g + 2W.
if args.W_over_ER is None:
    W = 0.3 * Eg
else:
    W = float(abs(args.W_over_ER) * E_R)
if W <= 0.0:
    raise ValueError("W must be > 0. Use --W_over_ER > 0, or omit it for W/E_g=0.3.")
if args.g_over_Eg_min <= 0.0:
    raise ValueError("Use --g_over_Eg_min > 0 to satisfy 0 < g/E_g.")
if args.g_over_Eg_max <= args.g_over_Eg_min:
    raise ValueError("Use --g_over_Eg_max > --g_over_Eg_min.")

# Match the three models at fixed (E_g, W), where W is the single-particle
# bandwidth.  Therefore the interband transition bandwidth is 2W for all three
# models, i.e. omega_max = E_g + 2W.
# Relations between W and hopping:
#   checkerboard: W = sqrt((E_g/2)^2 + (4 t_cb)^2) - E_g/2
#   2D parabolic/TB: interband width 8 t_p = 2W
#   1D parabolic/TB: interband width 4 t_1d = 2W
abs_t_cb = 0.25 * np.sqrt(W * (W + Eg))
abs_t_p = 0.25 * W
abs_t_1d = 0.50 * W

omega_max_cb = float(Eg + 2.0 * W)
omega_max_cb_check = float(np.sqrt(Eg * Eg + (8.0 * abs_t_cb) ** 2))
if not np.isclose(omega_max_cb_check, omega_max_cb, rtol=1e-12, atol=1e-12):
    raise RuntimeError("Inconsistent checkerboard bandwidth definition.")
Delta0_p = Eg + W
omega_max_p = Eg + 2.0 * W
Delta0_1d = Eg + W
omega_max_1d = Eg + 2.0 * W

# ------------------------------------------------------------
# JDOS functions.
# ------------------------------------------------------------
def j_checkerboard(om):
    om = np.asarray(om, float)
    out = np.zeros_like(om)
    mask = (om > Eg) & (om < omega_max_cb)
    if np.any(mask):
        s = om[mask] ** 2 - Eg**2
        m = 1.0 - s / (64.0 * abs_t_cb * abs_t_cb)
        m = np.clip(m, 0.0, 1.0)
        out[mask] = (om[mask] / (2.0 * np.pi**2 * abs_t_cb * np.sqrt(s))) * ellipk(m)
    return out


def j_parabolic(om):
    om = np.asarray(om, float)
    out = np.zeros_like(om)
    mask = np.abs(om - Delta0_p) < 4.0 * abs_t_p
    if np.any(mask):
        u = (om[mask] - Delta0_p) / (4.0 * abs_t_p)
        m = 1.0 - u * u
        m = np.clip(m, 0.0, 1.0)
        out[mask] = (1.0 / (2.0 * np.pi**2 * abs_t_p)) * ellipk(m)
    return out


def j_1d_parabolic(om):
    """Exact 1D JDOS per cell for Delta_k = Delta0_1d - 2 t_1d cos(k a).

    W is the single-particle bandwidth, so the
    interband transition bandwidth is 2W = 4 |t_1d|.
    """
    om = np.asarray(om, float)
    out = np.zeros_like(om)
    x = om - Delta0_1d
    mask = np.abs(x) < 2.0 * abs_t_1d
    if np.any(mask):
        out[mask] = 1.0 / (np.pi * np.sqrt(4.0 * abs_t_1d * abs_t_1d - x[mask] * x[mask]))
    return out


# ------------------------------------------------------------
# Robust KK base-table builder for Re Sigma(E_g - epsilon).
# ------------------------------------------------------------
def build_Re_base(j_func, omega_max, *, Nx, Neps, eps_max_frac):
    """
    ReSigma(omega=E_g-epsilon; g) = g^2 * Re_base(epsilon).
    """
    x_max = np.sqrt(max(omega_max - Eg, 0.0))
    if x_max <= 0.0:
        raise RuntimeError("omega_max <= E_g; continuum width is non-positive.")

    x_min = max(x_max / Nx, 1.0e-12)
    x = np.linspace(x_min, x_max, Nx)
    Om = Eg + x * x
    weight = 2.0 * x
    Im_base = -np.pi * j_func(Om)
    IW = Im_base * weight

    eps_min = 1.0e-12 * Eg
    eps_max = float(eps_max_frac) * Eg
    eps_grid = np.logspace(np.log10(eps_min), np.log10(eps_max), Neps)
    omega_grid = Eg - eps_grid
    Re_grid = np.empty_like(eps_grid)

    chunk = 40
    for i in range(0, Neps, chunk):
        j2 = min(i + chunk, Neps)
        w = omega_grid[i:j2][None, :]
        kernel = (1.0 / (Om[:, None] - w)) + (1.0 / (Om[:, None] + w))
        Re_grid[i:j2] = (1.0 / np.pi) * np.trapz(IW[:, None] * kernel, x, axis=0)

    return {
        "Eg": Eg,
        "x": x,
        "Om": Om,
        "IW": IW,
        "eps_min": eps_min,
        "eps_max": eps_max,
        "eps_grid": eps_grid,
        "logeps": np.log(eps_grid),
        "Re_grid": Re_grid,
    }


def _Re_base_direct(tbl, eps):
    eps = np.atleast_1d(np.asarray(eps, float))
    w = tbl["Eg"] - eps
    Om = tbl["Om"]
    x = tbl["x"]
    IW = tbl["IW"]

    Re = np.empty_like(eps)
    chunk = 40
    for i in range(0, len(eps), chunk):
        j2 = min(i + chunk, len(eps))
        wj = w[i:j2][None, :]
        kernel = (1.0 / (Om[:, None] - wj)) + (1.0 / (Om[:, None] + wj))
        Re[i:j2] = (1.0 / np.pi) * np.trapz(IW[:, None] * kernel, x, axis=0)
    return Re


def _ensure_eps_range(tbl, eps_new_max):
    eps_new_max = float(eps_new_max)
    eps_cap = 0.999 * tbl["Eg"]
    eps_new_max = min(eps_new_max, eps_cap)
    if eps_new_max <= tbl["eps_max"]:
        return

    logeps = tbl["logeps"]
    dlog = (logeps[-1] - logeps[0]) / (len(logeps) - 1)
    nnew = int(np.ceil((np.log(eps_new_max) - logeps[-1]) / dlog))
    if nnew <= 0:
        return

    logeps_new = logeps[-1] + dlog * np.arange(1, nnew + 1)
    eps_new = np.exp(logeps_new)
    Re_new = _Re_base_direct(tbl, eps_new)

    tbl["eps_grid"] = np.concatenate([tbl["eps_grid"], eps_new])
    tbl["logeps"] = np.concatenate([tbl["logeps"], logeps_new])
    tbl["Re_grid"] = np.concatenate([tbl["Re_grid"], Re_new])
    tbl["eps_max"] = float(tbl["eps_grid"][-1])


def Re_base_interp(tbl, eps):
    eps_arr = np.atleast_1d(np.asarray(eps, float))
    if np.any(eps_arr > tbl["eps_max"]):
        _ensure_eps_range(tbl, float(np.max(eps_arr)))
    eps_arr = np.clip(eps_arr, tbl["eps_min"], tbl["eps_max"])
    out = np.interp(np.log(eps_arr), tbl["logeps"], tbl["Re_grid"])
    if np.ndim(eps) == 0:
        return float(out[0])
    return out


def epsilon_pole_numeric_from_table(tbl, g):
    """
    Solve epsilon + ReSigma(E_g-epsilon; g) = 0.
    The physical lower polariton shift is delta omega_P = -epsilon;
    below we plot the positive magnitude epsilon/omega_0.
    """
    if g == 0.0:
        return 0.0

    g2 = g * g
    lo, hi = tbl["eps_min"], tbl["eps_max"]

    def f(eps):
        return eps + g2 * Re_base_interp(tbl, eps)

    flo, fhi = f(lo), f(hi)
    if flo > 0.0:
        return lo

    if fhi < 0.0:
        _ensure_eps_range(tbl, 0.99 * Eg)
        hi = min(tbl["eps_max"], 0.99 * Eg)
        fhi = f(hi)
        if fhi < 0.0:
            return np.nan

    return brentq(f, lo, hi, maxiter=500)


def build_Re_base_1d_parabolic(*, Ntheta, Neps, eps_max_frac):
    """
    ReSigma(omega=E_g-epsilon; g) = g^2 * Re_base(epsilon) for the 1D model.

    Uses Omega = E_g + 2W sin^2(theta), because W is the single-particle
    bandwidth and the interband transition bandwidth is 2W.  This removes both
    1D square-root endpoint singularities of the JDOS because dOmega/dtheta
    supplies sin(theta) cos(theta).
    """
    theta_min = 1.0e-10
    theta = np.linspace(theta_min, 0.5 * np.pi - theta_min, Ntheta)
    Om = Eg + 2.0 * W * np.sin(theta) ** 2
    weight = 4.0 * W * np.sin(theta) * np.cos(theta)
    Im_base = -np.pi * j_1d_parabolic(Om)
    IW = Im_base * weight

    eps_min = 1.0e-12 * Eg
    eps_max = float(eps_max_frac) * Eg
    eps_grid = np.logspace(np.log10(eps_min), np.log10(eps_max), Neps)
    omega_grid = Eg - eps_grid
    Re_grid = np.empty_like(eps_grid)

    chunk = 40
    for i in range(0, Neps, chunk):
        j2 = min(i + chunk, Neps)
        w = omega_grid[i:j2][None, :]
        kernel = (1.0 / (Om[:, None] - w)) + (1.0 / (Om[:, None] + w))
        Re_grid[i:j2] = (1.0 / np.pi) * np.trapz(IW[:, None] * kernel, theta, axis=0)

    return {
        "Eg": Eg,
        "x": theta,
        "Om": Om,
        "IW": IW,
        "eps_min": eps_min,
        "eps_max": eps_max,
        "eps_grid": eps_grid,
        "logeps": np.log(eps_grid),
        "Re_grid": Re_grid,
    }


# ------------------------------------------------------------
# Numerical data.
# ------------------------------------------------------------
print("=== Parameters (kHz) ===")
print(f"E_R={E_R:.6f}, kappa={kappa:.6f}, E_g=omega_0={Eg:.6f}, W={W:.6f}, W/E_g={W/Eg:.6f}")
print(f"|t_cb|={abs_t_cb:.6f}, |t_2D_parabolic|={abs_t_p:.6f}, |t_1D|={abs_t_1d:.6f}")
print("Building robust KK tables...")
tbl_cb = build_Re_base(
    j_checkerboard, omega_max_cb, Nx=args.Nx, Neps=args.Neps, eps_max_frac=args.eps_max_frac
)
tbl_p = build_Re_base(
    j_parabolic, omega_max_p, Nx=args.Nx, Neps=args.Neps, eps_max_frac=args.eps_max_frac
)
tbl_1d = build_Re_base_1d_parabolic(
    Ntheta=args.Nx, Neps=args.Neps, eps_max_frac=args.eps_max_frac
)
print("Done.")

g_over_Eg = np.linspace(args.g_over_Eg_min, args.g_over_Eg_max, args.Ng)
g_vals = g_over_Eg * Eg

eps_cb = np.array([epsilon_pole_numeric_from_table(tbl_cb, float(g)) for g in g_vals])
eps_p = np.array([epsilon_pole_numeric_from_table(tbl_p, float(g)) for g in g_vals])
eps_1d = np.array([epsilon_pole_numeric_from_table(tbl_1d, float(g)) for g in g_vals])

# omega_0 = E_g. We plot the positive magnitude epsilon/omega0 = -deltaomega/omega0.
delta_omega_cb_over_omega0 = eps_cb / omega0
delta_omega_p_over_omega0 = eps_p / omega0
delta_omega_1d_over_omega0 = eps_1d / omega0

# ------------------------------------------------------------
# Single styled plot
# ------------------------------------------------------------
AxesLabelSize = 18
TitleSize = 20
TicksSize = 19
LegendSize = 16
LabelSize = 16

color_list = ["Blue", "BlueViolet", "Red"]
dash_list = [[1, 0], [4, 2], [1, 1.5]]
lw = 1.6

fig = plt.figure()
fig, ax = plt.subplots(figsize=(6, 6))

xmin = 0.0
xmax = 0.02
ymin = 0.0
ymax = 0.010

xtick_major_spacing = 0.005
xtick_minor_spacing = 0.001
ytick_major_spacing = 0.002
ytick_minor_spacing = 0.001

ticks_pad = 7

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.xaxis.set_major_locator(ticker.MultipleLocator(xtick_major_spacing))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(xtick_minor_spacing))
ax.yaxis.set_major_locator(ticker.MultipleLocator(ytick_major_spacing))
ax.yaxis.set_minor_locator(ticker.MultipleLocator(ytick_minor_spacing))
ax.xaxis.set_tick_params(which="both", direction="in", top="on", pad=ticks_pad, labelsize=TicksSize)
ax.yaxis.set_tick_params(which="both", direction="in", right="on", pad=ticks_pad, labelsize=TicksSize)

labels = ["2D Check. (HOVHS)", "1D Parab.", "2D Parab."]
ax.plot(
    g_over_Eg,
    delta_omega_cb_over_omega0,
    dashes=dash_list[0],
    color=color_list[0],
    label=labels[0],
    linewidth=lw,
)
ax.plot(
    g_over_Eg,
    delta_omega_1d_over_omega0,
    dashes=dash_list[1],
    color=color_list[1],
    label=labels[1],
    linewidth=lw,
)
ax.plot(
    g_over_Eg,
    delta_omega_p_over_omega0,
    dashes=dash_list[2],
    color=color_list[2],
    label=labels[2],
    linewidth=lw,
)

ax.set_ylabel(r"$\delta\omega_{\mathrm{P}}/\omega_0$", fontsize=AxesLabelSize, labelpad=6)
ax.set_xlabel(r"$g / E_g$", fontsize=AxesLabelSize)

# Coordinates of legend.
lgloc = (0.07, 0.45)
lg_handle_size = 28 / LegendSize
lg_label_sp = 0.3
lg_borderpad = 0.2
lg_handletextpad = 0.5
ax.legend(
    loc=lgloc,
    fontsize=LegendSize,
    frameon=0,
    handlelength=lg_handle_size,
    labelspacing=lg_label_sp,
    borderpad=lg_borderpad,
    handletextpad=lg_handletextpad,
)

ax.text(
    0.0015,
    ymax - 0.0005,
    r"$\quad \,\,\,\,\,\omega_0 = E_g$" "\n" r"$W/E_g = 0.3$",
    fontsize=LabelSize,
    color="black",
    ha="left",
    va="top",
    bbox=dict(
        boxstyle="round,pad=0.2",
        edgecolor="black",
        facecolor="none",
        linewidth=1.2,
    ),
)

# Keep the full axes box visible and black.
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_color("black")
    spine.set_linewidth(1.0)

out_prefix = args.out_prefix + "_" if args.out_prefix else ""
out_base = f"{out_prefix}Pol_Shift_checkerboard_2Dparabolic_1Dparabolic_g_over_Eg"

plt.savefig(f"{out_base}.eps", format="eps", bbox_inches="tight", pad_inches=0.05)
plt.savefig(f"{out_base}.pdf", format="pdf", bbox_inches="tight", pad_inches=0.05)
plt.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)

print("\nSaved plot:")
print(f" - {out_base}.eps")
print(f" - {out_base}.pdf")
print(f" - {out_base}.png")

if not args.no_show:
    plt.show()
