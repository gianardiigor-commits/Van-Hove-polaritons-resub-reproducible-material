# Figure generation scripts

This repository contains the scripts and generated output files used to produce
Figures 2, 3, 10, 11, and 12 in the manuscript
"Formation of Cavity-Polaritons via High-Order Van Hove Singularities"
(https://arxiv.org/abs/2509.15849).

The scripts are written in Python and use NumPy, SciPy, and Matplotlib.  Unless
otherwise stated, the default parameters correspond to the manuscript convention
with `omega_0 = E_g` and single-particle bandwidth `W/E_g = 0.3`.

## Contents

| Manuscript figure | Script | Purpose | Output files |
| --- | --- | --- | --- |
| Figure 2 | `Spectral_function_check.py` | Computes and plots the checkerboard spectral function density map `A(omega)` as a function of `g/E_g` and `omega/E_g`. | Running the script saves `Aqw_vs_gtoGap_final.pdf`. |
| Figure 3 | `Pol_shift_2Dpar-check-1D.py` | Compares the lower-polariton shift for the checkerboard model, a 2D parabolic model, and a 1D parabolic model at fixed `(E_g, W)`. | `Pol_Shift_checkerboard_2Dparabolic_1Dparabolic_g_over_Eg.pdf`. |
| Figure 10 | `Pol_shift_finite_temp.py` | Computes the lower-polariton energy shift for several temperatures `k_B T/E_g`. | Reference output in this folder: `4_05_pol_shift_finite_temp.pdf`.|
| Figure 11 | `Self_finite_life.py` | Computes the real and imaginary parts of the photonic self-energy for nonzero fermionic broadening `eta_Sigma`. | Reference output in this folder: `4_05_Sigma_finite_life.pdf`. The current script displays the figures. 
| Figure 12 | `Pol_shift_finite_life.py` | Computes the lower-polariton energy shift for increasing fermionic broadening `eta_Sigma/E_g`. | `5_06_pol_shift_finite_life.pdf`. |



