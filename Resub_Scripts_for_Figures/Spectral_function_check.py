#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig.(2) Checkerboard spectral-function density plot.

This script replaces the input file DplotCheq1.txt of the first submission, with internally generated
checkerboard data for A(omega).  The plotting block is kept as close as
possible to the script Spectral_function_Cheq_plot_gtoGap.py of the first submission.

Units and default parameters:
    E_g = omega_0 = 1
    W / E_g = 0.3
    kappa / E_g = 0.0001

For the checkerboard model W is the single-particle bandwidth used in
Sec. IV / Eq. (13) of the manuscript:
    W = sqrt((E_g/2)^2 + (4 |t_cb|)^2) - E_g/2.
Therefore the vertical interband continuum spans
    E_g <= omega <= E_g + 2W,
with
    omega_max = sqrt(E_g^2 + (8 |t_cb|)^2) = E_g + 2W.
"""

import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from scipy.special import ellipk

try:
    integrate_trapezoid = np.trapezoid
except AttributeError:
    integrate_trapezoid = np.trapz

try:
    dir_path = os.path.abspath(os.path.dirname(__file__))
    os.chdir(dir_path)
except NameError:
    dir_path = os.getcwd()

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'cm'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate checkerboard A(omega) density-plot data and plot it.'
    )
    parser.add_argument('--nq', type=int, default=300)
    parser.add_argument('--nOmega', type=int, default=400)
    parser.add_argument('--g_over_Eg_min', type=float, default=0.0)
    parser.add_argument('--g_over_Eg_max', type=float, default=0.15)
    parser.add_argument('--Omega_min', type=float, default=0.75)
    parser.add_argument('--Omega_max', type=float, default=1.2)
    parser.add_argument('--W_over_Eg', type=float, default=0.3)
    parser.add_argument('--kappa_over_Eg', type=float, default=1.0e-4)
    parser.add_argument('--Nx', type=int, default=12000,
                        help='Integration grid for the Kramers-Kronig integral.')
    parser.add_argument('--out_base', type=str, default='Aqw_vs_gtoGap_final')
    parser.add_argument('--data_out', type=str, default='DplotCheq_checkerboard_generated.txt')
    parser.add_argument('--no_show', action='store_true')
    return parser.parse_args()


args = parse_args()

# Physical quantities in units of E_g.
Eg = 1.0
omega0 = Eg
W = float(args.W_over_Eg) * Eg
kappa_loss = float(args.kappa_over_Eg) * Eg

if W <= 0.0:
    raise ValueError('W_over_Eg must be positive.')
if kappa_loss <= 0.0:
    raise ValueError('kappa_over_Eg must be positive.')

# Checkerboard matching condition consistent with Sec. IV / Eq. (13):
# W is the single-particle bandwidth of either band,
#     W = sqrt((E_g/2)^2 + (4 |t_cb|)^2) - E_g/2.
# Hence |t_cb| = (1/4) sqrt[W (W + E_g)] and the interband
# continuum width is omega_max_cb - E_g = 2W.
abs_t_cb = 0.25 * np.sqrt(W * (W + Eg))
omega_max_cb = float(np.sqrt(Eg * Eg + (8.0 * abs_t_cb) ** 2))
interband_width = omega_max_cb - Eg

# Check.
if not np.isclose(W / Eg, 0.3, rtol=0.0, atol=1.0e-14):
    print('WARNING: W/E_g is not 0.3. Current value:', W / Eg)

print('=== Checkerboard spectral-function density plot ===')
print(f'E_g = omega_0 = {Eg:.12g}')
print(f'W/E_g = {W / Eg:.12g}')
print(f'kappa/E_g = {kappa_loss / Eg:.12g}')
print(f'|t_cb|/E_g = {abs_t_cb / Eg:.12g}')
print(f'omega_max_cb/E_g = {omega_max_cb / Eg:.12g}')
print(f'(omega_max_cb - E_g)/E_g = {interband_width / Eg:.12g}  # should be 2 W/E_g')
print(f'(omega_max_cb - E_g)/(2 E_g) = {interband_width / (2.0 * Eg):.12g}  # should be W/E_g')


def j_checkerboard(om):
    """Checkerboard JDOS entering Im Sigma^R."""
    om = np.asarray(om, dtype=float)
    out = np.zeros_like(om)
    mask = (om > Eg) & (om < omega_max_cb)
    if np.any(mask):
        s = om[mask] ** 2 - Eg ** 2
        m = 1.0 - s / (64.0 * abs_t_cb * abs_t_cb)
        m = np.clip(m, 0.0, 1.0)
        out[mask] = (
            om[mask]
            / (2.0 * np.pi ** 2 * abs_t_cb * np.sqrt(s))
            * ellipk(m)
        )
    return out


def ImSigma_base_checkerboard(omega):
    """Imaginary part without the g^2 factor: Im Sigma^R = g^2 Im_base."""
    return -np.pi * j_checkerboard(omega)


def build_KK_table(Nx):
    """Use Omega = E_g + x^2 to regularize the threshold singularity."""
    x_max = np.sqrt(omega_max_cb - Eg)
    x_min = max(x_max / Nx, 1.0e-12)
    x = np.linspace(x_min, x_max, Nx)
    Om = Eg + x * x


    # Re Sigma^R(omega;g) = -2 g^2 int dOmega Omega J(Omega)/(Omega^2-omega^2).
    # Since dOmega = 2x dx, the quantity below is Omega*J(Omega)*dOmega/dx.
    JOm = j_checkerboard(Om)
    Omega_J_weight = Om * JOm * 2.0 * x
    return x, Om, Omega_J_weight, x_min, x_max


def ReSigma_base_checkerboard(omega_grid, tbl):
    r"""Real part without the g^2 factor.

    Re Sigma_base^R(omega) = -2 PV int dOmega
        Omega J(Omega)/(Omega^2 - omega^2).

    This is equivalent to the positive-frequency Kramers-Kronig formula with
    Im Sigma_base^R(Omega) = -pi J(Omega):

        Re Sigma_base^R(omega) = 1/pi PV int dOmega Im Sigma_base^R(Omega)
            [1/(Omega-omega) + 1/(Omega+omega)].
    """
    x, Om, Omega_J_weight, x_min, x_max = tbl
    omega_grid = np.asarray(omega_grid, dtype=float)
    Re = np.empty_like(omega_grid)

    for i, w in enumerate(omega_grid):
        if Eg < w < omega_max_cb:
            x0 = np.sqrt(w - Eg)

            # Split 1/(Omega^2-w^2) = 1/[(Omega-w)(Omega+w)].
            # With Omega = Eg+x^2, Omega-w=(x-x0)(x+x0).
            H = Omega_J_weight / ((Om + w) * (x + x0))
            H0 = float(w * j_checkerboard(np.array([w]))[0] / (2.0 * w))
            # Explanation of H0:
            # Omega_J_weight / [(Omega+w)(x+x0)] at x0
            # = [w J(w) 2x0] / [(2w)(2x0)] = J(w)/2.
            denom = x - x0
            integrand = (H - H0) / denom
            close = np.isclose(denom, 0.0, rtol=0.0, atol=1.0e-14)
            if np.any(close):
                integrand[close] = np.interp(x0, x, np.gradient(H, x))
            pv_int = integrate_trapezoid(integrand, x) + H0 * np.log(abs((x_max - x0) / (x0 - x_min)))
        else:
            pv_int = integrate_trapezoid(Omega_J_weight / (Om * Om - w * w), x)

        Re[i] = -2.0 * pv_int

    return Re


# Generate A(omega, g).
q_a = np.linspace(args.g_over_Eg_min, args.g_over_Eg_max, args.nq)
Omega_a = np.linspace(args.Omega_min, args.Omega_max, args.nOmega) * Eg

tbl = build_KK_table(args.Nx)
Re_base_Omega = ReSigma_base_checkerboard(Omega_a, tbl)
Im_base_Omega = ImSigma_base_checkerboard(Omega_a)

Aqw = np.empty((args.nOmega, args.nq), dtype=float)
for i, g_over_Eg in enumerate(q_a):
    g = g_over_Eg * Eg
    ReSigma = g * g * Re_base_Omega
    ImSigma = g * g * Im_base_Omega
    Gamma = kappa_loss - ImSigma
    denom = (Omega_a - omega0 - ReSigma) ** 2 + Gamma ** 2
    # Manuscript convention: A(omega) = -(1/pi) Im D^R_ph(omega).
    Aqw[:, i] = Eg * Gamma / (np.pi * denom)

np.savetxt(
    args.data_out,
    np.column_stack([
        np.repeat(q_a, args.nOmega),
        np.tile(Omega_a / Eg, args.nq),
        Aqw.T.reshape(-1),
    ]),
    header=(
        'Generated checkerboard spectral-function data. Columns: '
        'g/E_g, omega/E_g, A(omega)*E_g. '
        f'W_single_particle/E_g={W / Eg:.16g}; '
        f'interband_width/E_g={(omega_max_cb - Eg) / Eg:.16g}; '
        f'kappa/E_g={kappa_loss / Eg:.16g}; '
        f'omega_0/E_g={omega0 / Eg:.16g}; '
        f'|t_cb|/E_g={abs_t_cb / Eg:.16g}; '
        f'omega_max_cb/E_g={omega_max_cb / Eg:.16g}.'
    ),
)
print(f'Saved generated data: {args.data_out}')


Aqw_hm = np.flipud(Aqw)

qmin_tot = q_a[0]
qmax_tot = q_a[args.nq - 1]
Omega_tot_min = Omega_a[0] / Eg
Omega_tot_max = Omega_a[args.nOmega - 1] / Eg

print(qmin_tot)
print(qmax_tot)
print(Omega_tot_min)
print(Omega_tot_max)

#%% Renormalizing data
Omega_min = args.Omega_min
Omega_max = args.Omega_max

min_Aqw = 0
max_Aqw = 20

for i in range(0, args.nOmega):
    if Omega_a[i] / Eg >= Omega_min:
        imin = max(i - 1, 0)
        print(imin)
        print(Omega_a[imin] / Eg)
        break

for i in range(0, args.nOmega):
    if Omega_a[i] / Eg >= Omega_max or i == args.nOmega - 1:
        imax = i
        print(imax)
        print(Omega_a[imax] / Eg)
        break

Aqw_hm_rnm = Aqw_hm.copy()
for i in range(0, args.nq):
    for j in range(0, args.nOmega):
        if Aqw_hm[j, i] > max_Aqw:
            Aqw_hm_rnm[j, i] = max_Aqw
        if Aqw_hm[j, i] < min_Aqw:
            Aqw_hm_rnm[j, i] = min_Aqw

Aqw_hm_rnm_cut = Aqw_hm_rnm[args.nOmega - imax - 1:args.nOmega - imin][:]

dq = (q_a[1] - q_a[0])
qmin = q_a[0] - dq / 2
qmax = q_a[args.nq - 1] + dq / 2

print(qmin)
print(qmax)

#%% heatmap plot cell
AxesLabelSize = 18
TitleSize = 18
TicksSize = 18
LegendSize = 16
LabelSize = 18

xtick_major_spacing1 = 0.05
xtick_minor_spacing1 = 0.01
ytick_major_spacing_rep = 0.05
ytick_minor_spacing_rep = 0.01
ticks_pad = 4
title_pad = 10

xmin = 0
xmax = 0.15
ymin = 0.9
ymax = 1.1

ratio = 0.15 / (ymax - ymin)

fig = plt.figure()
fig, ax = plt.subplots(1, 1, sharex=True, sharey=False, figsize=(6, 6))

ax.set_ylim([ymin, ymax])
ax.yaxis.set_tick_params(which='both', direction='out', left='on', pad=ticks_pad, labelsize=TicksSize)
ax.yaxis.set_major_locator(ticker.MultipleLocator(ytick_major_spacing_rep))
ax.yaxis.set_minor_locator(ticker.MultipleLocator(ytick_minor_spacing_rep))
ax.set_xlim([xmin, xmax])
ax.xaxis.set_major_locator(ticker.MultipleLocator(xtick_major_spacing1))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(xtick_minor_spacing1))
ax.xaxis.set_tick_params(which='both', direction='out', bottom='on', pad=ticks_pad, labelsize=TicksSize)

ax.set_xlabel(r'$g/E_g$', fontsize=AxesLabelSize, labelpad=1)
ax.set_ylabel(r'$\omega/E_g$', fontsize=AxesLabelSize, labelpad=0)

cax = ax.imshow(Aqw_hm_rnm_cut, interpolation='none', cmap='inferno',
                extent=[qmin, qmax, Omega_min, Omega_max], aspect=ratio)

cbar = plt.colorbar(cax, fraction=0.03, pad=0.04, ax=ax)
cbar.ax.tick_params(labelsize=LegendSize)

ax.set_title(r'$A(\omega) E_g$', fontsize=TitleSize, pad=title_pad)

color_at_20 = matplotlib.colormaps['inferno'](20 / max_Aqw)

ax.text(0.045, 0.950, r'$\omega_{\mathrm{P}}(g)$',
        fontsize=LabelSize, color=color_at_20, ha='left', va='top')

ax.text(0.12, 1.025, 'Interband\np-h continuum',
        fontsize=LegendSize, color='white', ha='center', va='bottom')

ax.text(0.12, 0.960, 'Zero\nabsorption',
      fontsize=LegendSize, color='white', ha='center', va='bottom')

ax.axhline(y=1.0008, color='white', linestyle='--', linewidth=1.4)

ax.text(
    0.01, ymax - 0.01,
    r'$\quad \,\,\,\,\omega_0 = E_g$'
    '\n'
    r'$W/E_g = 0.3$',
    fontsize=LabelSize,
    color='white',
    ha='left',
    va='top',
    bbox=dict(
        boxstyle='round,pad=0.2',
        edgecolor='white',
        facecolor='none',
        linewidth=1.2
    )
)

plt.savefig(f'{args.out_base}.eps', format='eps', bbox_inches='tight', pad_inches=0.05)
plt.savefig(f'{args.out_base}.pdf', format='pdf', bbox_inches='tight', pad_inches=0.05)

print('Saved plot:')
print(f' - {args.out_base}.eps')
print(f' - {args.out_base}.pdf')

if not args.no_show:
    plt.show()
