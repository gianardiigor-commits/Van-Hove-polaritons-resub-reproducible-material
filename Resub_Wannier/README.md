# Wannier Estimates for the Checkerboard Cavity-QED Model

This repository contains the scripts used to estimate the lattice-model
parameters discussed in Sec. V C of the paper:

- the tight-binding band-gap `E_g`;
- the nearest-neighbor hopping `t`;
- the cavity-assisted hoppings `J_x` and `J_y`.

The calculation starts from the continuum model for ultracold fermionic atoms
in a checkerboard optical lattice coupled to a single-mode cavity. The scanned
experimental knobs are the lattice depth `V_0` and the optical-lattice phase
`theta`.

## Paper References

Sec. V A introduces the continuum potential

```
V(r) = -V_0 [cos^2(k_L x) + cos^2(k_L y)
             + 2 cos(theta) cos(k_L x) cos(k_L y)]              Eq. (15)
```

and its tight-binding reduction in a basis of generalized Wannier functions,
Eq. (16) and Eq. (17). In this repository, `theta` is the input parameter of
the scan. The reported `E_g` is the positive onsite energy difference extracted from the Wannier Hamiltonian,

```
E_g = |epsilon_A - epsilon_B|
    = |H_11(R=0) - H_22(R=0)|,
```

read from `chk_hr.dat` after Wannier90 has run.

The hopping `t` is computed from the off-diagonal A-B block of the same
Wannier Hamiltonian. In the notation of Eq. (17), the code evaluates

```
t(R) = <w_A,0 | H | w_B,R>
     = (1/N_k) sum_k exp(-i 2 pi k.R)
       [U^\dagger(k) H(k) U(k)]_{12}.
```

Here `U(k)` is the Wannier90 gauge matrix read from `chk.chk.fmt`, and `H(k)`
is built from the continuum single-particle Hamiltonian in the two-band Wannier
subspace. The main script uses `wannier_nn_hopping_from_xsf.py --method
wannier90_unk` for this estimate, and then cross-checks it against the
Wannier90 interpolation formula implemented by `--method wannier90`.

For the checkerboard unit cell there are four equivalent nearest-neighbor A-B
matrix elements,

```
R = (0,0,0), (0,-1,0), (-1,0,0), (-1,-1,0).
```

The script checks that they agree within the requested tolerance and uses the
`R = (0,0,0)` value as the representative hopping. Since the Wannier functions
are defined only up to a phase, this raw hopping can be complex. The reported
CSV columns `t_r_re` and `t_r_im` contain

```
t_r = t exp[-i arg(t)],
```

with the default phase convention, so `t_r` is real up to numerical noise.

Sec. V B introduces the light-matter interaction term. For the choice
`q_c = 2 k_L`, the relevant spatial profile is

```
eta_1D(r) = eta_0 cos(2 k_L x).
```

The projection onto the Wannier basis gives the cavity-assisted hopping term
in Eq. (19). The quantities estimated here are the matrix elements entering
Eq. (21) and Eq. (22):

```
J_x / eta_0 = <f_A,R | cos(2 k_L x) | f_B,R+delta_1>,
J_y / eta_0 = <f_A,R | cos(2 k_L x) | f_B,R+delta_2>.
```

Sec. V C reports a representative estimate near `V_0 = 5 E_{r,L}` and
`theta = 1.333`. This value of `theta`.

For this point the calculation gives approximately
`E_g = 3.185 E_{r,L}`, `t = 0.170 E_{r,L}`,
`J_x ~= 0.027 eta_0`, and `J_y ~= -0.0086 eta_0`, up to a phase convention.

## Repository Contents

- `scan_v0_theta.py`: main script. It scans `theta` at fixed `V_0`, generates
  the Wannier90 input files, runs Wannier90, extracts `E_g`, `t`, `J_x`, and
  `J_y`, and writes `results.csv`.
- `checkerboard_seedgen.py`: builds the Bloch problem for Eq. (15), then
  generates `chk.win`, `chk.mmn`, `chk.amn`, `chk.eig`, and the `UNK*` files
  used by Wannier90.
- `wannier_nn_hopping_from_xsf.py`: reads the Wannier90 output and computes
  matrix elements between Wannier functions. The main script uses the methods
  `wannier90_unk`, `wannier90`, and `cos2x`.
- `utility/plot_wannier_slice.py`: creates 2D images of the Wannier functions
  from the `.xsf` files.
- `tests/test_checkerboard_seedgen_plane_wave.py`: tests the plane-wave solver
  and provides the utility mode used to produce band-structure plots.
- `wannier90.x` and `w90chk2chk.x`: local Wannier90 binaries used by the
  pipeline. They can be replaced by a compatible Wannier90 installation.

## Requirements

Python 3 is required, with:

```bash
python -m pip install numpy scipy matplotlib
```

Wannier90 is also required. The main script calls the local binaries
`./wannier90.x` and `./w90chk2chk.x` directly, while `checkerboard_seedgen.py`
also calls `wannier90.x -pp` through `PATH`. Before running from the repository
root, use:

```bash
export PATH="$PWD:$PATH"
```

Energies are expressed in units of the checkerboard-lattice recoil energy
`E_{r,L}`. The default value `k_L = 1` makes the coordinates used in the
integrals dimensionless; with `q_c = 2 k_L`, the cavity operator is `cos(2 x)`
in the code.

## Main Run

To run the representative `V_0 = 5` point discussed above:

```bash
PATH="$PWD:$PATH" python scan_v0_theta.py \
  --V0 5 \
  --theta_min 1.3335777587004611 \
  --theta_max 1.3335777587004611 \
  --n 1 \
  --num_bands 2 \
  --outdir scan_v0_5_theta_1.333578_2band
```

To scan several values of `theta`, set different `--theta_min`,
`--theta_max`, and `--n`.

## What `scan_v0_theta.py` Does

For each value of `theta`, the script:

1. creates a subdirectory `theta_XX.XXXXXX`;
2. runs `checkerboard_seedgen.py` for the potential in Eq. (15);
3. runs Wannier90 and converts the checkpoint with `w90chk2chk.x -u2f`;
4. reads the positive tight-binding band-gap `E_g` from `chk_hr.dat`;
5. generates `chk_00001.xsf`, `chk_00002.xsf`, and the slices
   `wf01_slice.png`, `wf02_slice.png`;
6. produces a band-structure plot inside the same `theta_XX.XXXXXX`
   subdirectory;
7. computes `t` as the Fourier transform of the off-diagonal Wannier
   Hamiltonian matrix element between nearest-neighbor A and B Wannier
   functions, following Eq. (17);
8. computes the overlaps with `cos(2 k_L x)` that give `J_x/eta_0` and
   `J_y/eta_0`, following Eq. (19), Eq. (21), and Eq. (22);
9. writes the aggregate table `results.csv` in the scan directory.

The code checks the symmetry relations between equivalent nearest-neighbor
pairs. If a numerical check fails and the remaining scan points should still be
attempted, use `--keep_going`.

## Output

The output directory has a name of the form:

```text
scan_v0_5_theta_1.333578_1.333578/
```

or the path provided through `--outdir`.

Inside it:

- `results.csv`: final scan table;
- `theta_XX.XXXXXX/`: Wannier90 output and diagnostics for one value of
  `theta`;
- `theta_XX.XXXXXX/chk.wout`, `chk_hr.dat`, `chk_centres.xyz`,
  `chk.chk.fmt`: Wannier90 files useful for checks;
- `theta_XX.XXXXXX/wf01_slice.png`, `wf02_slice.png`: slices of the two
  Wannier functions;

No aggregate hopping plots are written in the scan directory.

The columns in `results.csv` are:

- `V0`: lattice depth used in Eq. (15);
- `theta`: optical-lattice phase in radians;
- `E_g`: positive tight-binding band-gap
  `|H_11(R=0) - H_22(R=0)|`;
- `t_r_re`, `t_r_im`: nearest-neighbor A-B hopping after the phase rotation
  `t_r = t exp[-i arg(t)]`, which makes `t` real in the chosen convention;
- `Jcos_rx_re`, `Jcos_rx_im`: `J_x/eta_0` coefficient associated with bonds
  along `x`;
- `Jcos_ry_re`, `Jcos_ry_im`: `J_y/eta_0` coefficient associated with bonds
  along `y`.

The sign of individual hopping matrix elements can depend on the phase
convention for the Wannier functions and on the chosen nearest-neighbor vector.
For comparison with Eq. (21) and Eq. (22), it is often useful to inspect both
the absolute values and the physical anisotropy `delta J = J_x - J_y`.

## Included Numerical Example

The included file
`scan_v0_5_theta_1.333578_2band/results.csv` contains the representative
`V_0 = 5`, `theta = 1.3335777587004611` calculation. It gives

```text
E_g ~= 3.184845 E_{r,L}
t   ~= 0.169959 E_{r,L}
J_x / eta_0 ~= 0.027012
J_y / eta_0 ~= -0.008596
```

The imaginary parts of these hoppings are negligible numerical residuals after
the phase rotation.
