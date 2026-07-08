"""
Fig.(10) Lower polariton energy shift for several values of the temperature.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.special import ellipk, lambertw
from scipy.optimize import brentq

# -----------------------------
# Parameters
# -----------------------------
Eg = 1.0
Nratio = 1.0          # N_cell / N
W_over_Eg_target = 0.3
# Sec. IV convention:
# W is the single-particle bandwidth,
#   W = sqrt((E_g/2)^2 + (4t)^2) - E_g/2.
# Therefore the vertical interband continuum extends from E_g to E_g + 2W.
W = W_over_Eg_target * Eg
W_target = W  # backward-compatible alias: now this is the PDF single-particle W
t = 0.25 * np.sqrt(W * (W + Eg))
taus = [0.0, 0.3, 0.45, 0.7]  # k_B T / E_g values

# range 0 <= g <= 0.02
gtilde = np.linspace(0.0, 0.02, 31)
gvals = gtilde * Eg

omega_max = float(Eg + 2.0 * W)
Aconst = 512.0 * t * t / Eg
# Consistency check: sqrt(Eg^2 + 64 t^2) == Eg + 2W in this convention.
omega_max_check = float(np.sqrt(Eg**2 + 64.0 * t * t))
if not np.isclose(omega_max_check, omega_max, rtol=1e-12, atol=1e-12):
    raise RuntimeError("Inconsistent checkerboard bandwidth definition.")

# -----------------------------
# Exact JDOS for checkerboard case
# -----------------------------
def j_of_omega(omega):
    omega = np.asarray(omega, dtype=float)
    out = np.zeros_like(omega)
    mask = (omega > Eg) & (omega < omega_max)
    if np.any(mask):
        m = 1.0 - (omega[mask]**2 - Eg**2) / (64.0 * t * t)
        m = np.clip(m, 0.0, 1.0)
        out[mask] = (
            omega[mask]
            / (2.0 * np.pi**2 * abs(t) * np.sqrt(omega[mask]**2 - Eg**2))
            * ellipk(m)
        )
    return out

# -----------------------------
# Robust KK integration grid:
# omega' = Eg + x^2, domega' = 2x dx
# -----------------------------
Nx = 30000
x_max = np.sqrt(omega_max - Eg)
x_min = x_max / Nx
x = np.linspace(x_min, x_max, Nx)
omega_prime = Eg + x * x
jac = 2.0 * x
j_grid = j_of_omega(omega_prime)

def thermal_factor_grid(tau):
    if tau == 0.0:
        return np.ones_like(omega_prime)
    beta = 1.0 / (tau * Eg)
    return np.tanh(beta * omega_prime / 4.0)

tf_cache = {tau: thermal_factor_grid(tau) for tau in taus}

# -----------------------------
# Exact finite-T ReSigma
# ReΣ(ω;T) = -2 g^2 S ∫ dω' [ω'J(ω')/(ω'^2-ω^2)] tanh(βω'/4)
# -----------------------------
def resigma_exact(omega, g, tau):
    tf = tf_cache[tau]
    integrand = (omega_prime * j_grid / (omega_prime**2 - omega**2)) * tf * jac
    return -2.0 * (g**2) * Nratio * np.trapz(integrand, x)

# -----------------------------
# δω_P = ω0 - ωP = ε > 0
# with ω0 = Eg and linearized pole equation:
# ε = - ReΣ(Eg - ε; T)
# -----------------------------
def epsilon_numeric(g, tau):
    if np.isclose(g, 0.0):
        return 0.0
    def f(eps):
        return eps + resigma_exact(Eg - eps, g, tau)
    return brentq(f, 1e-10, 0.9, xtol=1e-12, maxiter=300)

# -----------------------------
# Analytic finite-T approximation
# ε(T) = [2 F_T B / 3]^{2/3} [W((3/2) A^{3/2}/(F_T B))]^{2/3}
# -----------------------------
def epsilon_analytic(g, tau):
    if np.isclose(g, 0.0):
        return 0.0
    FT = 1.0 if tau == 0.0 else np.tanh(1.0 / (4.0 * tau))
    B = Nratio * g * g * np.sqrt(Eg) / (4.0 * np.sqrt(2.0) * np.pi * abs(t))
    z = 1.5 * (Aconst ** 1.5) / (FT * B)
    return ((2.0 * FT * B) / 3.0) ** (2.0 / 3.0) * (np.real(lambertw(z, 0)) ** (2.0 / 3.0))

# -----------------------------
# Compute curves
# -----------------------------
eps_num = {
    tau: np.array([epsilon_numeric(g, tau) for g in gvals]) / Eg
    for tau in taus
}
eps_an = {
    tau: np.array([epsilon_analytic(g, tau) for g in gvals]) / Eg
    for tau in taus
}

# -----------------------------
# Plot styling
# -----------------------------
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'cm'

AxesLabelSize = 18
TitleSize = 20
TicksSize = 19
LegendSize = 16
LabelSize = 16

color_list = ['Blue', 'Red', 'DarkOrange', 'Purple']
lw = 1.6

fig, ax = plt.subplots(figsize=(6, 6))

xmin = 0.0
xmax = 0.02
ymin = 0.0
ymax = 0.010

xtick_major_spacing = 0.005
xtick_minor_spacing = 0.0025
ytick_major_spacing = 0.002
ytick_minor_spacing = 0.0005
ticks_pad = 7

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.xaxis.set_major_locator(ticker.MultipleLocator(xtick_major_spacing))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(xtick_minor_spacing))
ax.yaxis.set_major_locator(ticker.MultipleLocator(ytick_major_spacing))
ax.yaxis.set_minor_locator(ticker.MultipleLocator(ytick_minor_spacing))
ax.xaxis.set_tick_params(which='both', direction='in', top='on', pad=ticks_pad, labelsize=TicksSize)
ax.yaxis.set_tick_params(which='both', direction='in', right='on', pad=ticks_pad, labelsize=TicksSize)

# Curves: same color for equal k_B T/E_g, solid numeric and dashed analytic.
for tau, color in zip(taus, color_list):
    ax.plot(gtilde, eps_num[tau],
            linestyle='-', color=color, linewidth=lw,
            label=rf'${tau:.2f}$')

    ax.plot(gtilde, eps_an[tau],
            linestyle='--', color=color, linewidth=lw,
            label='_nolegend_')

# Labels
ax.set_xlabel(r'$g / E_g$', fontsize=AxesLabelSize)
ax.set_ylabel(r'$\delta \omega_{\mathrm{P}} / \omega_0$', fontsize=AxesLabelSize)

# Legend
lgloc = (0.09, 0.44)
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
    title=r'$k_B T/E_g$',
    title_fontsize=LegendSize,
    handletextpad=lg_handletextpad
)

# Annotation box
ax.text(
    0.0015, ymax - 0.0005,
    r'$\quad \,\,\,\,\,\omega_0 = E_g$' + '\n' + rf'$W/E_g = {W_over_Eg_target:g}$',
    fontsize=LabelSize,
    color='black',
    ha='left',
    va='top',
    bbox=dict(
        boxstyle='round,pad=0.2',
        edgecolor='black',
        facecolor='none',
        linewidth=1.2
    )
)

plt.tight_layout()

# Save if desired
# plt.savefig('FiniteT_shift_T0_T04.pdf', format='pdf', bbox_inches='tight', pad_inches=0.05)
# plt.savefig('FiniteT_shift_T0_T04.eps', format='eps', bbox_inches='tight', pad_inches=0.05)

plt.show()
