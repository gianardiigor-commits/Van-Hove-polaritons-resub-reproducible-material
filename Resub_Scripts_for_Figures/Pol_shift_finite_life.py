"""
Fig.(12) Lower polariton energy shift for increasing values of the fermionic broadeining.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.special import ellipk
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# ----------------------------
# Aesthetics
# ----------------------------
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "cm"

AxesLabelSize = 18
TicksSize = 19
LegendSize = 15
LabelSize = 16
lw = 1.8
color_list = ["Blue", "BlueViolet", "Red", "DarkOrange", "ForestGreen", "Purple"]

# ----------------------------
# Model / numerical parameters
# ----------------------------
a = 1.0
Eg = 4.0
Nratio = 1.0
W_over_Eg_target = 0.3
# Sec. IV convention:
# W is the single-particle bandwidth,
#   W = sqrt((E_g/2)^2 + (4t)^2) - E_g/2.
# Therefore the vertical interband continuum extends from E_g to E_g + 2W.
W = W_over_Eg_target * Eg
W_target = W  # backward-compatible alias: now this is the PDF single-particle W
t = 0.25 * np.sqrt(W * (W + Eg))
omega_max_check = float(np.sqrt(Eg ** 2 + 64.0 * t * t))
if not np.isclose(omega_max_check, Eg + 2.0 * W, rtol=1e-12, atol=1e-12):
    raise RuntimeError("Inconsistent checkerboard bandwidth definition.")

# Include eta_Sigma = 0 and the retained finite-lifetime curves.
eta_ratios = np.array([0.0, 5.0e-4, 1.0e-3, 1.5e-3], dtype=float)

# Same g/Eg window as Finite_temp.py, sampled densely for smooth curves.
gtilde = np.linspace(0.0, 0.02, 121)

# Convergence parameters for eta > 0
n_samples = 220_000
nbins_E = 3200

# Frequency grid for finite-eta Kramers-Kronig
# made denser around omega/Eg ~ 1, relevant for the pole equation
w1 = np.linspace(0.0, 0.5, 121)
w2 = np.linspace(0.5, 1.5, 801)
w2_dense = np.linspace(0.95, 1.05, 801)
w2_below_edge = 1.0 - np.geomspace(1.0e-6, 0.05, 700)
w2_above_edge = 1.0 + np.geomspace(1.0e-6, 0.05, 700)
w3 = np.linspace(1.5, 3.2, 171)
w_over_Eg_full = np.unique(np.concatenate([w1, w2, w2_dense, w2_below_edge, w2_above_edge, w3]))
omegas_full = w_over_Eg_full * Eg

# ----------------------------
# Monte Carlo sampling in diamond RBZ: |kx| + |ky| <= pi/a
# ----------------------------
def sample_k_diamond(n_samples, a=1.0, seed=0):
    rng = np.random.default_rng(seed)
    kmax = np.pi / a
    kx_out = np.empty(n_samples, dtype=np.float64)
    ky_out = np.empty(n_samples, dtype=np.float64)
    filled = 0
    while filled < n_samples:
        batch = int(max(60_000, (n_samples - filled) * 1.5))
        kx = rng.uniform(-kmax, kmax, batch)
        ky = rng.uniform(-kmax, kmax, batch)
        mask = (np.abs(kx) + np.abs(ky)) <= kmax
        kx_acc, ky_acc = kx[mask], ky[mask]
        take = min(n_samples - filled, kx_acc.size)
        if take:
            kx_out[filled:filled + take] = kx_acc[:take]
            ky_out[filled:filled + take] = ky_acc[:take]
            filled += take
    return kx_out, ky_out


def Eplus_from_k(kx, ky, t=1.0, a=1.0, Eg=4.0):
    eps = -2.0 * t * (np.cos(kx * a) + np.cos(ky * a))
    return np.sqrt((Eg / 2.0) ** 2 + eps ** 2)


# ----------------------------
# Exact finite-window omega-integral (analytic primitive)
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
    return y / (2.0 * eta * eta * (y * y + eta * eta)) + np.arctan(y / eta) / (2.0 * eta ** 3)


def I0_finite(a, b, Omega, eta, tol=1e-14):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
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
        y0 = -Omega - a[~mask]
        out[~mask] = J_d0(y1, eta) - J_d0(y0, eta)
    return out


# ----------------------------
# Histogram for E
# ----------------------------
def build_hist(values, vmin, vmax, nbins):
    edges = np.linspace(vmin, vmax, nbins + 1)
    counts, _ = np.histogram(values, bins=edges)
    prob = counts / counts.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, prob


# ----------------------------
# Exact ImSigma using E histogram (symmetric bands ξ± = ±E)
# Output: ImSigma / [ (g/Eg)^2 Eg ]
# ----------------------------
def imsigma_scaled_from_hist(omegas, E_centers, E_prob, eta):
    out = np.zeros_like(omegas, dtype=np.float64)
    E = E_centers
    xi_minus = -E
    xi_plus = +E
    for i, Om in enumerate(omegas):
        if Om <= 0.0:
            out[i] = 0.0
            continue
        I1 = I0_finite(xi_minus, xi_plus - Om, Om, eta)
        I2 = I0_finite(xi_plus, xi_minus - Om, Om, eta)
        out[i] = -(eta ** 2 / np.pi) * np.sum(E_prob * (I1 + I2))
    return out * Eg


# ----------------------------
# Kramers-Kronig from positive-frequency ImSigma
# For a retarded phonon self-energy:
#   ImSigma(-w) = -ImSigma(w), ReSigma(-w) = ReSigma(w)
# hence, for w > 0,
#   ReSigma(w) = (1/pi) PV ∫_0^∞ ImSigma(u) [1/(u-w) + 1/(u+w)] du
# Output: ReSigma / [ (g/Eg)^2 Eg ]
# ----------------------------
def resigma_scaled_from_kk_positive_grid(w, imw):
    w = np.asarray(w, dtype=np.float64)
    imw = np.asarray(imw, dtype=np.float64)
    out = np.empty_like(imw)
    b = w[-1]
    dimw = np.gradient(imw, w, edge_order=2)

    mask0 = w > 0.0
    out[0] = (2.0 / np.pi) * trapezoid(imw[mask0] / w[mask0], w[mask0])

    idx = np.arange(len(w))
    for i in range(1, len(w) - 1):
        wi = w[i]
        mask = idx != i
        singular_reg = np.empty_like(imw)
        singular_reg[mask] = (imw[mask] - imw[i]) / (w[mask] - wi)
        singular_reg[i] = dimw[i]
        regular = imw / (w + wi)
        pv_first = trapezoid(singular_reg, w) + imw[i] * np.log((b - wi) / wi)
        second = trapezoid(regular, w)
        out[i] = (pv_first + second) / np.pi

    out[-1] = out[-2]
    return out


# ----------------------------
# Exact eta = 0 ReSigma / [ (g/Eg)^2 Eg ]
# obtained from the eta -> 0 limit using the exact JDOS integral.
# Below threshold (omega < Eg) there is no principal-value singularity.
# ----------------------------
omega_max = float(Eg + 2.0 * W)


def j_of_omega(omega):
    omega = np.asarray(omega, dtype=float)
    out = np.zeros_like(omega)
    mask = (omega > Eg) & (omega < omega_max)
    if np.any(mask):
        m = 1.0 - (omega[mask] ** 2 - Eg ** 2) / (64.0 * t * t)
        m = np.clip(m, 0.0, 1.0)
        out[mask] = (
            omega[mask]
            / (2.0 * np.pi ** 2 * abs(t) * np.sqrt(omega[mask] ** 2 - Eg ** 2))
            * ellipk(m)
        )
    return out


Nx0 = 12_000
x_max = np.sqrt(omega_max - Eg)
x_min = x_max / Nx0
x_grid = np.linspace(x_min, x_max, Nx0)
omega_prime = Eg + x_grid * x_grid
base_eta0 = omega_prime * j_of_omega(omega_prime) * (2.0 * x_grid)


def resigma_scaled_eta0_grid(omega_values, chunk_size=120):
    omega_values = np.asarray(omega_values, dtype=float)
    out = np.empty_like(omega_values)
    op2 = omega_prime ** 2
    for start in range(0, len(omega_values), chunk_size):
        stop = min(start + chunk_size, len(omega_values))
        om = omega_values[start:stop]
        integrand = base_eta0[:, None] / (op2[:, None] - om[None, :] ** 2)
        out[start:stop] = -2.0 * Eg * Nratio * trapezoid(integrand, x_grid, axis=0)
    return out


# ----------------------------
# Pole equation
# e = δω_P / Eg = (ω0 - ωP)/Eg, with ω0 = Eg
# Using ReSigma_scaled(x; eta) = ReSigma(ω) / [ (g/Eg)^2 Eg ] at x = ω/Eg:
#   e = - (g/Eg)^2 ReSigma_scaled(1 - e; eta)
# ----------------------------
def epsilon_numeric_from_interp(g_tilde, re_interp, eps_max=0.25):
    if np.isclose(g_tilde, 0.0):
        return 0.0

    def f(eps):
        return eps + (g_tilde ** 2) * float(re_interp(1.0 - eps))

    scan = np.geomspace(1.0e-9, eps_max, 3500)
    vals = np.array([f(eps) for eps in scan])

    sign_changes = np.where(
        np.isfinite(vals[:-1]) & np.isfinite(vals[1:]) & (vals[:-1] * vals[1:] < 0.0)
    )[0]
    if sign_changes.size == 0:
        raise RuntimeError(
            f"No sign change found for g/Eg={g_tilde:.6f}. "
            "Refine the ReSigma grid or enlarge eps_max."
        )

    i = sign_changes[0]
    return brentq(f, scan[i], scan[i + 1], xtol=1e-13, rtol=1e-12, maxiter=200)


# ----------------------------
# Build ReSigma curves
# ----------------------------
kx, ky = sample_k_diamond(n_samples, a=a, seed=3)
Eplus = Eplus_from_k(kx, ky, t=t, a=a, Eg=Eg)
E_min, E_max = float(Eplus.min()), float(Eplus.max())
E_cent, E_prob = build_hist(Eplus, E_min, E_max, nbins_E)

re_interp_curves = {}

finite_eta_ratios = eta_ratios[eta_ratios > 0.0]
for eta_ratio in finite_eta_ratios:
    eta = eta_ratio * Eg
    im_scaled = imsigma_scaled_from_hist(omegas_full, E_cent, E_prob, eta)
    re_scaled = resigma_scaled_from_kk_positive_grid(w_over_Eg_full, im_scaled)
    re_interp_curves[eta_ratio] = PchipInterpolator(w_over_Eg_full, re_scaled, extrapolate=False)

# eta = 0: dedicated dense grid below threshold.
w_eta0_a = np.linspace(0.55, 0.95, 350)
w_eta0_b = 1.0 - np.geomspace(1.0e-6, 0.05, 600)
w_over_Eg_eta0 = np.unique(np.concatenate([w_eta0_a, w_eta0_b]))
re_scaled_eta0 = resigma_scaled_eta0_grid(Eg * w_over_Eg_eta0)
re_interp_curves[0.0] = PchipInterpolator(w_over_Eg_eta0, re_scaled_eta0, extrapolate=False)

# ----------------------------
# Compute polariton shift curves
# ----------------------------
eps_curves = {}
for eta_ratio in eta_ratios:
    re_interp = re_interp_curves[eta_ratio]
    eps_curves[eta_ratio] = np.array([epsilon_numeric_from_interp(gt, re_interp) for gt in gtilde])

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(6.0, 6.0))

xmin = 0.0
xmax = 0.02
ymin = 0.0
ymax = 0.010

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.xaxis.set_major_locator(ticker.MultipleLocator(0.005))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.0025))

ytick_major_spacing = 0.002
ax.yaxis.set_major_locator(ticker.MultipleLocator(ytick_major_spacing))
ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.0005))

ax.xaxis.set_tick_params(which="both", direction="in", top=True, pad=7, labelsize=TicksSize)
ax.yaxis.set_tick_params(which="both", direction="in", right=True, pad=7, labelsize=TicksSize)

line_styles = ["-", "--", "-.", ":"]

for i, eta_ratio in enumerate(eta_ratios):
    ax.plot(
        gtilde,
        eps_curves[eta_ratio],
        linestyle=line_styles[i],
        color=color_list[i],
        linewidth=lw,
        label=rf"${eta_ratio:.4f}$",
    )

ax.set_xlabel(r"$g / E_g$", fontsize=AxesLabelSize)
ax.set_ylabel(r"$\delta \omega_{\mathrm{P}} / \omega_0$", fontsize=AxesLabelSize)

ax.legend(
    loc=(0.07, 0.38),
    fontsize=LegendSize,
    frameon=False,
    handlelength=28 / LegendSize,
    labelspacing=0.3,
    borderpad=0.2,
    title=r"$\eta_{\Sigma}/E_g$",
    title_fontsize=LegendSize,
    handletextpad=0.5,
)

ax.text(
    0.0015,
    ymax - 0.0005,
    r"$\quad \,\,\,\,\,\omega_0 = E_g$" + "\n" + rf"$W/E_g = {W_over_Eg_target:g}$",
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

plt.tight_layout()
plt.savefig("polariton_shift_from_ReSigma_eta_W03.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
plt.savefig("5_06_pol_shift_finite_life.pdf", bbox_inches="tight", pad_inches=0.05)
