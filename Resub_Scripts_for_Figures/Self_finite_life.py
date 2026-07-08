"""
Fig.(11) Imaginary and real part of the photonic self energy for a nonzero fermionic broadeining.
"""


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
from scipy.special import ellipk

if hasattr(np, "trapezoid"):
    trapezoid = np.trapezoid
elif hasattr(np, "trapz"):
    trapezoid = np.trapz
else:
    def trapezoid(y, x, axis=-1):
        y = np.asarray(y)
        x = np.asarray(x)
        return np.sum(0.5 * (np.take(y, range(1, y.shape[axis]), axis=axis) +
                             np.take(y, range(0, y.shape[axis] - 1), axis=axis)) *
                      np.diff(x), axis=axis)

# ----------------------------
# Aesthetics
# ----------------------------
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "cm"

AxesLabelSize = 20
TitleSize = 20
TicksSize = 19
LegendSize = 18
LabelSize = 16
lw = 1.6
color_list = ["Blue", "BlueViolet", "Red"]
ticks_pad = 7
lg_handle_size = 28 / LegendSize
lg_label_sp = 0.3
lg_borderpad = 0.2
lg_handletextpad = 0.5
ls_im = "-"
ls_re = "--"


# ----------------------------
# Exact finite-window frequency integral (analytic primitive)
# ----------------------------
def F_general(x, d, eta):
    denom = d * d + eta * eta
    return (
        (1.0 / (8.0 * d * denom))
        * np.log(((x + d) ** 2 + eta * eta) / ((x - d) ** 2 + eta * eta))
        + (1.0 / (4.0 * eta * denom))
        * (np.arctan((x - d) / eta) + np.arctan((x + d) / eta))
    )


def J_d0(y, eta):
    return y / (2 * eta * eta * (y * y + eta * eta)) + np.arctan(y / eta) / (2 * eta**3)


def I0_finite(a, b, Omega, eta, tol=1e-14):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    Omega = np.asarray(Omega, dtype=np.float64)
    a, b, Omega = np.broadcast_arrays(a, b, Omega)
    c = 0.5 * (a + b)
    d = 0.5 * (a - b)
    x1 = -c
    x0 = -Omega - c
    out = np.empty_like(c)
    mask = np.abs(d) > tol
    if np.any(mask):
        out[mask] = F_general(x1[mask], d[mask], eta) - F_general(x0[mask], d[mask], eta)
    if np.any(~mask):
        y1 = -a[~mask]
        y0 = -Omega[~mask] - a[~mask]
        out[~mask] = J_d0(y1, eta) - J_d0(y0, eta)
    return out


# ----------------------------
# Exact T=0 JDOS for the checkerboard model
# Here Eg and t are generic.
# The transition energy is omega = 2E_k, with support
# Eg < omega < sqrt(Eg^2 + 64 t^2).
# ----------------------------
def jdos_checkerboard(omega, Eg, t):
    omega = np.asarray(omega, dtype=np.float64)
    out = np.zeros_like(omega)
    omega_max = np.sqrt(Eg * Eg + 64.0 * t * t)
    mask = (omega > Eg) & (omega < omega_max)
    if np.any(mask):
        m = 1.0 - (omega[mask] ** 2 - Eg * Eg) / (64.0 * t * t)
        m = np.clip(m, 0.0, 1.0)
        out[mask] = (
            omega[mask]
            / (2.0 * np.pi**2 * abs(t) * np.sqrt(omega[mask] ** 2 - Eg * Eg))
            * ellipk(m)
        )
    return out


def simpson_weights_uniform(x):
    """Composite Simpson weights for an equally spaced grid with an odd number of points."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 3 or (n - 1) % 2 != 0:
        raise ValueError("Simpson weights require an odd number of grid points >= 3.")
    h = (x[-1] - x[0]) / (n - 1)
    w = np.empty(n, dtype=np.float64)
    w[0] = h / 3.0
    w[-1] = h / 3.0
    w[1:-1:2] = 4.0 * h / 3.0
    w[2:-1:2] = 2.0 * h / 3.0
    return w


def trapezoid_weights_nonuniform(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        raise ValueError("Need at least two grid points.")
    w = np.empty_like(x)
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    return w


# ----------------------------
# Robust JDOS grid: omega' = Eg + x^2, domega' = 2x dx
# This is the important for small eta: it resolves
# the threshold singularity analytically instead of sampling the 2D RBZ.
# ----------------------------
def build_jdos_x_grid(Eg, t, n_x=50001):
    if n_x % 2 == 0:
        n_x += 1
    omega_max = float(np.sqrt(Eg * Eg + 64.0 * t * t))
    x_max = np.sqrt(omega_max - Eg)
    # small but nonzero lower bound, as in the finite-T script
    x_min = x_max / (10.0 * n_x)
    x = np.linspace(x_min, x_max, n_x, dtype=np.float64)
    omega_prime = Eg + x * x
    jac = 2.0 * x
    j_grid = jdos_checkerboard(omega_prime, Eg, t)
    wx = simpson_weights_uniform(x)
    return x, omega_prime, jac, j_grid, wx, omega_max


# ----------------------------
# Finite-eta ImSigma using the exact JDOS, not a 2D RBZ quadrature.
# This removes the oscillations caused by undersampling the sharp eta-kernel.
# ----------------------------
def im_kernel_finite_eta(Omega, omega_prime, eta):
    E = 0.5 * omega_prime
    xi_minus = -E
    xi_plus = +E
    I1 = I0_finite(xi_minus, xi_plus - Omega, Omega, eta)
    I2 = I0_finite(xi_plus, xi_minus - Omega, Omega, eta)
    return -(eta**2 / np.pi) * (I1 + I2)


def imsigma_finite_eta_from_jdos(omegas, omega_prime, j_grid, jac, wx, eta, chunk_size=24):
    omegas = np.asarray(omegas, dtype=np.float64)
    spectral_weights = wx * j_grid * jac
    out = np.zeros_like(omegas)

    for start in range(0, len(omegas), chunk_size):
        stop = min(start + chunk_size, len(omegas))
        Om = omegas[start:stop, None]
        kernel = im_kernel_finite_eta(Om, omega_prime[None, :], eta)
        out[start:stop] = kernel @ spectral_weights

    return out


# ----------------------------
# eta = 0 curves at T = 0
# ImSigma/g^2 = -pi J(omega)
# ReSigma/g^2 = -2 PV int d omega' omega' J(omega')/(omega'^2 - omega^2)
# The Re part is evaluated with the same x-grid and an explicit PV subtraction.
# ----------------------------


# ----------------------------
# Stable finite-eta response from the exact T=0 JDOS
# ----------------------------
def sigma_finite_eta_from_jdos_complex(omegas, omega_prime, j_grid, jac, wx, eta, chunk_size=200):
    """
    Retarded response obtained from the eta=0 spectral representation by
    evaluating omega -> omega + i Gamma, with Gamma = 2 eta. The factor 2 is
    the natural transition broadening when the two electronic lines each carry
    a width eta. This avoids a second numerical KK transform and removes the
    ringing that appears for very small eta.

    Sigma(omega)/g^2 = int dOmega J(Omega)
        [1/(omega + i Gamma - Omega) - 1/(omega + i Gamma + Omega)].
    """
    omegas = np.asarray(omegas, dtype=np.float64)
    spectral_weights = wx * j_grid * jac
    out = np.empty_like(omegas, dtype=np.complex128)
    gamma = 2.0 * eta
    delta = omega_prime[None, :]

    for start in range(0, len(omegas), chunk_size):
        stop = min(start + chunk_size, len(omegas))
        z = omegas[start:stop, None] + 1j * gamma
        kernel = 1.0 / (z - delta) - 1.0 / (z + delta)
        out[start:stop] = kernel @ spectral_weights

    return out.real, out.imag


def imsigma_eta0_from_jdos(omegas, Eg, t):
    return -np.pi * jdos_checkerboard(omegas, Eg, t)


def _H_for_pv(x, omega_eval, Eg, t):
    op = Eg + x * x
    return op * jdos_checkerboard(op, Eg, t) * (2.0 * x) / (op + omega_eval)


def resigma_eta0_from_jdos_pv(omegas, x, omega_prime, j_grid, jac, wx, Eg, t):
    omegas = np.asarray(omegas, dtype=np.float64)
    omega_max = float(omega_prime[-1])
    G = omega_prime * j_grid * jac
    out = np.empty_like(omegas)

    x_min = float(x[0])
    x_max = float(x[-1])

    for i, w in enumerate(omegas):
        # The eta=0 Re part has a genuine threshold divergence at omega = Eg.
        if np.isclose(w, Eg, rtol=0.0, atol=1e-13 * Eg):
            out[i] = np.nan
            continue

        if Eg < w < omega_max:
            x0 = np.sqrt(w - Eg)
            H = G / (omega_prime + w)
            H0 = float(_H_for_pv(np.array([x0]), w, Eg, t)[0])
            denom = x * x - x0 * x0

            regularized = np.empty_like(x)
            close = np.abs(denom) < 1e-13 * max(1.0, x0 * x0)
            regularized[~close] = (H[~close] - H0) / denom[~close]

            if np.any(close):
                # Removable singularity: dH/dx at x0 divided by 2x0.
                dx_fd = min(1e-5 * max(1.0, x0), 0.25 * min(x0 - x_min, x_max - x0))
                if not np.isfinite(dx_fd) or dx_fd <= 0.0:
                    regularized[close] = 0.0
                else:
                    Hp = float(_H_for_pv(np.array([x0 + dx_fd]), w, Eg, t)[0])
                    Hm = float(_H_for_pv(np.array([x0 - dx_fd]), w, Eg, t)[0])
                    regularized[close] = (Hp - Hm) / (2.0 * dx_fd) / (2.0 * x0)

            pv_analytic = (1.0 / (2.0 * x0)) * (
                np.log(abs((x_max - x0) / (x_max + x0)))
                - np.log(abs((x_min - x0) / (x_min + x0)))
            )
            integral = np.dot(wx, regularized) + H0 * pv_analytic
        else:
            integral = np.dot(wx, G / (omega_prime * omega_prime - w * w))

        out[i] = -2.0 * integral

    return out


# ----------------------------
# Omega grid for finite eta and KK.
# It is intentionally non-uniform: very dense around omega/Eg ~ 1,
# coarser only where the kernel is smooth. This is much more efficient than
# a uniformly ultradense grid up to the cutoff.
# ----------------------------
def make_refined_omega_grid(Eg, eta_min, wmax_over_Eg=10.0):
    eta_over_Eg = eta_min / Eg
    fine_step = min(5.0e-4, max(eta_over_Eg / 2.5, 1.5e-4))

    pieces = [
        np.arange(0.0, 0.50, 0.0025),
        np.arange(0.50, 0.75, 0.0010),
        np.arange(0.75, 1.70, fine_step),
        np.arange(1.70, 3.00, 0.0015),
        np.arange(3.00, wmax_over_Eg + 0.010, 0.010),
        np.array([0.0, 0.8, 1.0, 1.2, 1.5, wmax_over_Eg]),
    ]
    w_over_Eg = np.round(np.concatenate(pieces), 12)
    w_over_Eg = np.unique(w_over_Eg)
    w_over_Eg = w_over_Eg[(w_over_Eg >= 0.0) & (w_over_Eg <= wmax_over_Eg)]
    return Eg * w_over_Eg


# ----------------------------
# Dedicated eta=0 plotting grid near the true threshold.
# The eta=0 curves are singular at omega = Eg.  A uniform omega-grid samples
# this badly and, worse, matplotlib connects the two sides of the singularity
# if they are stored in a single continuous array.  We therefore build two
# separate branches which accumulate geometrically toward Eg and plot them with
# a NaN separator.
# ----------------------------
def make_eta0_threshold_plot_grid(
    wmin_over_Eg=0.8,
    wmax_over_Eg=1.2,
    gap_over_Eg=2.0e-5,
    n_far=260,
    n_near=600,
):
    if not (0.0 < gap_over_Eg < min(1.0 - wmin_over_Eg, wmax_over_Eg - 1.0)):
        raise ValueError("gap_over_Eg must be positive and smaller than the plot distance from 1.")

    # Far pieces keep a regular visual sampling away from the singularity.
    below_far = np.linspace(wmin_over_Eg, 0.95, n_far, endpoint=False)
    above_far = np.linspace(1.05, wmax_over_Eg, n_far)

    # Near pieces use eps = |omega/Eg - 1| on a geometric mesh, so that many
    # points are placed where the JDOS/ReSigma vary fastest.
    eps_below = np.geomspace(0.05, gap_over_Eg, n_near)
    eps_above = np.geomspace(gap_over_Eg, 0.05, n_near)
    below_near = 1.0 - eps_below
    above_near = 1.0 + eps_above

    below = np.unique(np.r_[below_far, below_near])
    below = below[(below >= wmin_over_Eg) & (below < 1.0 - gap_over_Eg / 2.0)]
    below.sort()

    above = np.unique(np.r_[above_near, above_far])
    above = above[(above > 1.0 + gap_over_Eg / 2.0) & (above <= wmax_over_Eg)]
    above.sort()

    return below, above


# ----------------------------
# Optional Kramers-Kronig on a non-uniform positive-frequency grid.
# Subtraction with trapezoid weights on the refined grid.
# The dense threshold mesh plus the smooth JDOS integral suppresses ringing
# for eta/Eg << 1.
# ----------------------------
def resigma_from_kk_positive_grid_nonuniform(w, imw):
    w = np.asarray(w, dtype=np.float64)
    imw = np.asarray(imw, dtype=np.float64)
    if w[0] != 0.0:
        raise ValueError("The first omega grid point must be zero.")
    if np.any(np.diff(w) <= 0.0):
        raise ValueError("The omega grid must be strictly increasing.")

    weights = trapezoid_weights_nonuniform(w)
    b = w[-1]
    out = np.empty_like(imw)
    dimw = np.gradient(imw, w, edge_order=2)
    indices = np.arange(len(w))

    mask0 = w > 0.0
    out[0] = (2.0 / np.pi) * np.dot(weights[mask0], imw[mask0] / w[mask0])

    for i in range(1, len(w) - 1):
        wi = w[i]
        mask = indices != i

        singular_reg = np.empty_like(imw)
        singular_reg[mask] = (imw[mask] - imw[i]) / (w[mask] - wi)
        singular_reg[i] = dimw[i]

        regular = imw / (w + wi)

        pv_first = np.dot(weights, singular_reg) + imw[i] * np.log((b - wi) / wi)
        second = np.dot(weights, regular)
        out[i] = (pv_first + second) / np.pi

    out[-1] = out[-2]
    return out


def set_visible_ylim(ax, x, series_list, xmin, xmax, pad_fraction=0.08):
    mask = (x >= xmin) & (x <= xmax)
    visible_chunks = []
    for series in series_list:
        y = np.asarray(series)[mask]
        y = y[np.isfinite(y)]
        if y.size:
            visible_chunks.append(y)
    if not visible_chunks:
        return
    visible = np.concatenate(visible_chunks)
    ymin = float(np.min(visible))
    ymax = float(np.max(visible))
    if np.isclose(ymin, ymax):
        pad = 1.0 if np.isclose(ymin, 0.0) else abs(ymin) * pad_fraction
    else:
        pad = (ymax - ymin) * pad_fraction
    ax.set_ylim(ymin - pad, ymax + pad)


def apply_self_plot_axis_style(ax):
    ax.xaxis.set_tick_params(
        which="both",
        direction="in",
        top="on",
        pad=ticks_pad,
        labelsize=TicksSize,
    )
    ax.yaxis.set_tick_params(
        which="both",
        direction="in",
        right="on",
        pad=ticks_pad,
        labelsize=TicksSize,
    )


def apply_self_plot_legend_style(ax, loc="best", fontsize=LegendSize):
    return ax.legend(
        loc=loc,
        fontsize=fontsize,
        frameon=0,
        handlelength=lg_handle_size,
        labelspacing=lg_label_sp,
        borderpad=lg_borderpad,
        title=r"",
        title_fontsize=fontsize,
        handletextpad=lg_handletextpad,
    )


# ----------------------------
# Parameters
# ----------------------------
a = 1.0
Eg = 4.0
target_W_over_Eg = 0.3
# Sec. IV convention:
# W is the single-particle bandwidth,
#   W = sqrt((E_g/2)^2 + (4t)^2) - E_g/2.
# Therefore t/E_g = (1/4) sqrt[(W/E_g)(1 + W/E_g)] and
# the vertical interband continuum extends from E_g to E_g + 2W.
t_over_Eg = 0.25 * np.sqrt(target_W_over_Eg * (target_W_over_Eg + 1.0))
t = t_over_Eg * Eg
W = np.sqrt((Eg / 2) ** 2 + (4 * t) ** 2) - Eg / 2
W_over_Eg = W / Eg
omega_max_check = np.sqrt(Eg * Eg + 64.0 * t * t)
if not np.isclose(omega_max_check, Eg + 2.0 * W, rtol=1e-12, atol=1e-12):
    raise RuntimeError("Inconsistent checkerboard bandwidth definition.")
scale_to_W = W_over_Eg**2
scale_sigma = Eg * scale_to_W       # multiply Sigma/g^2 by W^2/Eg

# eta_Sigma values. eta_combined is the small eta_Sigma used in the combined Re/Im plot.
etas = [0.1, 0.01]          # absolute eta
eta_combined = 0.003 * Eg   # eta_Sigma/Eg = 0.003
etas_to_compute = sorted(set(etas + [eta_combined]))

# Convergence controls.  Keep the finite-eta grid moderate for speed, and use
# a denser independent grid for the eta=0 analytic reference near omega = Eg.
n_x_jdos = 6001
n_x_jdos_eta0 = 12001
chunk_size_eta = 200

# Dense threshold grid for the small-eta curves.
omegas = make_refined_omega_grid(Eg, min(etas_to_compute), wmax_over_Eg=10.0)
w_over_Eg_full = omegas / Eg
x_plot_min, x_plot_max = 0.5, 1.5

# ----------------------------
# Precomputation
# ----------------------------
x_jdos, omega_prime, jac_prime, j_grid, wx_jdos, omega_max = build_jdos_x_grid(
    Eg, t, n_x=n_x_jdos
)
x_jdos_eta0, omega_prime_eta0, jac_prime_eta0, j_grid_eta0, wx_jdos_eta0, _ = build_jdos_x_grid(
    Eg, t, n_x=n_x_jdos_eta0
)

results = {}
for eta in etas_to_compute:
    re_unscaled, im_unscaled = sigma_finite_eta_from_jdos_complex(
        omegas, omega_prime, j_grid, jac_prime, wx_jdos, eta, chunk_size=chunk_size_eta
    )
    results[eta] = {
        "im": im_unscaled * scale_sigma,
        "re": re_unscaled * scale_sigma,
    }

# eta = 0, T = 0 curves from the exact JDOS formulas.
# They are dashed reference curves only for the combined plot.  We evaluate
# the two sides of the threshold separately on a geometrically refined grid.
# The NaN separator prevents matplotlib from drawing an unphysical line across
# the true singularity at omega = Eg.
w_eta0_below_over_Eg, w_eta0_above_over_Eg = make_eta0_threshold_plot_grid(
    wmin_over_Eg=0.8,
    wmax_over_Eg=1.2,
    gap_over_Eg=2.0e-5,
    n_far=260,
    n_near=600,
)
w_eta0_plot_over_Eg = np.r_[w_eta0_below_over_Eg, np.nan, w_eta0_above_over_Eg]
omega_eta0_below = Eg * w_eta0_below_over_Eg
omega_eta0_above = Eg * w_eta0_above_over_Eg
omega_eta0_eval = np.r_[omega_eta0_below, omega_eta0_above]

im_eta0_eval = imsigma_eta0_from_jdos(omega_eta0_eval, Eg, t) * scale_sigma
re_eta0_eval = (
    resigma_eta0_from_jdos_pv(
        omega_eta0_eval,
        x_jdos_eta0,
        omega_prime_eta0,
        j_grid_eta0,
        jac_prime_eta0,
        wx_jdos_eta0,
        Eg,
        t,
    )
    * scale_sigma
)

n_below_eta0 = len(w_eta0_below_over_Eg)
im_eta0_plot = np.r_[im_eta0_eval[:n_below_eta0], np.nan, im_eta0_eval[n_below_eta0:]]
re_eta0_plot = np.r_[re_eta0_eval[:n_below_eta0], np.nan, re_eta0_eval[n_below_eta0:]]

# ----------------------------
# Plot 1: ImSigma only
# ----------------------------
fig1, ax1 = plt.subplots(1, 1, figsize=(6.5, 5.0))

for i, eta in enumerate(etas):
    ax1.plot(
        w_over_Eg_full,
        results[eta]["im"],
        color=color_list[i],
        lw=lw,
        ls=ls_im,
        label=fr"$\eta_{{\Sigma}}/E_g={eta/Eg:g}$",
    )

ax1.set_xlim(x_plot_min, x_plot_max)
ax1.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
ax1.xaxis.set_minor_locator(ticker.MultipleLocator(0.05))

apply_self_plot_axis_style(ax1)

ax1.set_xlabel(r"$\omega/E_g$", fontsize=AxesLabelSize, labelpad=10)
ax1.set_ylabel(
    r"$\operatorname{Im}\Sigma^{R}_{\mathrm{ph}}"
    r"\left/\left(g/W\right)^{2}E_g \right.$",
    fontsize=AxesLabelSize,
    labelpad=5,
)
set_visible_ylim(ax1, w_over_Eg_full, [results[eta]["im"] for eta in etas], x_plot_min, x_plot_max)

apply_self_plot_legend_style(ax1)

ax1.text(
    0.97,
    0.95,
    fr"$W/E_g={W_over_Eg:g}$, $t/E_g={t_over_Eg:g}$",
    transform=ax1.transAxes,
    fontsize=LabelSize,
    ha="right",
    va="top",
    bbox=dict(boxstyle="round,pad=0.2", edgecolor="black", facecolor="none", linewidth=1.2),
)

plt.tight_layout()

# ----------------------------
# Plot 2: ReSigma only
# ----------------------------
fig2, ax2 = plt.subplots(1, 1, figsize=(6.5, 5.0))

for i, eta in enumerate(etas):
    ax2.plot(
        w_over_Eg_full,
        results[eta]["re"],
        color=color_list[i],
        lw=lw,
        ls=ls_re,
        label=fr"$\eta_{{\Sigma}}/E_g={eta/Eg:g}$",
    )

ax2.set_xlim(x_plot_min, x_plot_max)
ax2.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
ax2.xaxis.set_minor_locator(ticker.MultipleLocator(0.05))

apply_self_plot_axis_style(ax2)

ax2.set_xlabel(r"$\omega/E_g$", fontsize=AxesLabelSize, labelpad=10)
ax2.set_ylabel(
    r"$\operatorname{Re}\Sigma^{R}_{\mathrm{ph}}"
    r"\left/\left(g/W\right)^{2}E_g \right.$",
    fontsize=AxesLabelSize,
    labelpad=5,
)
set_visible_ylim(ax2, w_over_Eg_full, [results[eta]["re"] for eta in etas], x_plot_min, x_plot_max)

apply_self_plot_legend_style(ax2)

ax2.text(
    0.97,
    0.95,
    fr"$W/E_g={W_over_Eg:g}$, $t/E_g={t_over_Eg:g}$",
    transform=ax2.transAxes,
    fontsize=LabelSize,
    ha="right",
    va="top",
    bbox=dict(boxstyle="round,pad=0.2", edgecolor="black", facecolor="none", linewidth=1.2),
)

plt.tight_layout()

# ----------------------------
# Plot 3: ReSigma and ImSigma together
# Solid: finite eta. Dashed: eta = 0, T = 0 from exact JDOS formulas.
# ----------------------------
fig3, ax3 = plt.subplots(1, 1, figsize=(6.5, 5.0))

ax3.plot(
    w_over_Eg_full,
    results[eta_combined]["im"],
    color="Red",
    lw=lw,
    ls="-",
    label=r"$\operatorname{Im}\Sigma^R_{\mathrm{ph}}$",
)
ax3.plot(
    w_over_Eg_full,
    results[eta_combined]["re"],
    color="Blue",
    lw=lw,
    ls="-",
    label=r"$\operatorname{Re}\Sigma^R_{\mathrm{ph}}$",
)
ax3.plot(
    w_eta0_plot_over_Eg,
    im_eta0_plot,
    color="Red",
    lw=lw,
    ls="--",
    label="_nolegend_",
)
ax3.plot(
    w_eta0_plot_over_Eg,
    re_eta0_plot,
    color="Blue",
    lw=lw,
    ls="--",
    label="_nolegend_",
)

ax3.set_xlim(0.8, 1.2)
ax3.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
ax3.xaxis.set_minor_locator(ticker.MultipleLocator(0.05))

apply_self_plot_axis_style(ax3)

ax3.set_xlabel(r"$\omega/E_g$", fontsize=AxesLabelSize, labelpad=10)
ax3.set_ylabel(
    r"$\Sigma^{R}_{\mathrm{ph}}"
    r"\left/\left(g/W\right)^{2}E_g \right.$",
    fontsize=AxesLabelSize,
    labelpad=5,
)
# Keep the finite-eta curves readable; eta=0 has a true threshold divergence.
set_visible_ylim(
    ax3,
    w_over_Eg_full,
    [results[eta_combined]["im"], results[eta_combined]["re"]],
    0.8,
    1.2,
)
ymin3, ymax3 = ax3.get_ylim()
ax3.set_ylim(ymin3, 1.5)
ymin3, _ = ax3.get_ylim()
ax3.vlines(
    1.0,
    ymin3,
    0.0,
    color="Red",
    lw=lw,
    linestyles="--",
    label="_nolegend_",
)
ax3.vlines(
    1.0,
    0.0,
    1.5,
    color="Blue",
    lw=lw,
    linestyles="--",
    label="_nolegend_",
)

apply_self_plot_legend_style(ax3, fontsize=LegendSize - 4)

param_textprops = dict(fontsize=LabelSize, color="black")
param_labels = VPacker(
    children=[
        TextArea(r"$\eta_{\Sigma}/E_g$", textprops=param_textprops),
        TextArea(r"$W/E_g$", textprops=param_textprops),
    ],
    align="right",
    pad=0,
    sep=2,
)
param_equals = VPacker(
    children=[
        TextArea(r"$=$", textprops=param_textprops),
        TextArea(r"$=$", textprops=param_textprops),
    ],
    align="center",
    pad=0,
    sep=2,
)
param_values = VPacker(
    children=[
        TextArea(fr"${eta_combined/Eg:g}$", textprops=param_textprops),
        TextArea(fr"${W_over_Eg:g}$", textprops=param_textprops),
    ],
    align="left",
    pad=0,
    sep=2,
)
param_box = HPacker(
    children=[param_labels, param_equals, param_values],
    align="center",
    pad=0,
    sep=2,
)
anchored_param_box = AnchoredOffsetbox(
    loc="lower right",
    child=param_box,
    pad=0.2,
    borderpad=0.0,
    frameon=True,
    bbox_to_anchor=(0.956, 0.05),
    bbox_transform=ax3.transAxes,
)
anchored_param_box.patch.set_boxstyle("round,pad=0.2")
anchored_param_box.patch.set_edgecolor("black")
anchored_param_box.patch.set_facecolor("none")
anchored_param_box.patch.set_linewidth(1.2)
ax3.add_artist(anchored_param_box)

plt.tight_layout()
plt.show()
