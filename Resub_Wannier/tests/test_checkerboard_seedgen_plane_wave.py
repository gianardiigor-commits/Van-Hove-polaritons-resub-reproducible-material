import argparse
import math
import os
import sys
import unittest

import numpy as np

import checkerboard_seedgen as cb

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    HAS_MPL = False


class TestPlaneWaveBlochSolver(unittest.TestCase):
    def test_pw_basis_index(self) -> None:
        G_int, G_index = cb.pw_basis(1)
        self.assertEqual(G_int.shape, (9, 3))
        self.assertEqual(len(G_index), 9)
        self.assertIn((0, 0, 0), G_index)
        self.assertIn((1, -1, 0), G_index)
        self.assertIn((-1, 1, 0), G_index)

    def test_build_Hk_free_electron(self) -> None:
        p = cb.Params(V0=0.0, Gap=0.0, kL=1.0, Gmax=1)
        G_int, _G_index = cb.pw_basis(p.Gmax)
        Vdiff = cb.fourier_coeffs(p)
        _A, B = cb.lattice_vectors(p)
        k_cart = np.array([0.1, -0.2, 0.0])
        H = cb.build_Hk(k_cart, G_int, Vdiff, p)

        G_cart = G_int @ B
        kk = k_cart[None, :] + G_cart
        T = np.sum(kk[:, :2] ** 2, axis=1) / (p.kL ** 2)
        np.testing.assert_allclose(np.diag(H).real, T, rtol=0, atol=1e-12)
        off = H - np.diag(np.diag(H))
        np.testing.assert_allclose(off, 0.0, rtol=0, atol=1e-12)

    def test_build_Hk_hermitian(self) -> None:
        p = cb.Params(V0=1.0, Gap=4.0 * 1.0 * math.cos(0.3 * np.pi), kL=1.0, Gmax=1)
        G_int, _G_index = cb.pw_basis(p.Gmax)
        Vdiff = cb.fourier_coeffs(p)
        H = cb.build_Hk(np.zeros(3), G_int, Vdiff, p)
        np.testing.assert_allclose(H, H.conj().T, rtol=0, atol=1e-12)

    def test_solve_all_kpoints_free(self) -> None:
        p = cb.Params(V0=0.0, Gap=0.0, kL=1.0, Gmax=1, num_bands=3, mp_grid=(2, 2, 1))
        kpts = cb.monkhorst_pack_kpoints(p.mp_grid)
        eigvals, coeffs, G_int, _G_index = cb.solve_all_kpoints(kpts, p)
        _A, B = cb.lattice_vectors(p)
        G_cart = G_int @ B
        for ik in range(kpts.shape[0]):
            k_cart = kpts[ik] @ B
            kk = k_cart[None, :] + G_cart
            T = np.sum(kk[:, :2] ** 2, axis=1) / (p.kL ** 2)
            expect = np.sort(T)[:p.num_bands]
            np.testing.assert_allclose(eigvals[ik], expect, rtol=0, atol=1e-12)
        self.assertEqual(coeffs.shape[1], p.num_bands)

    @unittest.skipUnless(HAS_MPL, "matplotlib not installed")
    def test_plot_band1_free(self) -> None:
        p = cb.Params(V0=0.0, Gap=0.0, kL=1.0, Gmax=1, num_bands=1, mp_grid=(8, 8, 1))
        kpts = cb.monkhorst_pack_kpoints(p.mp_grid)
        eigvals, _coeffs, _G_int, _G_index = cb.solve_all_kpoints(kpts, p)
        _A, B = cb.lattice_vectors(p)
        k_cart = kpts @ B

        fig, ax = plt.subplots()
        sc = ax.scatter(k_cart[:, 0], k_cart[:, 1], c=eigvals[:, 0], s=16)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("k_x")
        ax.set_ylabel("k_y")
        ax.set_title("Band 1 (free-electron)")
        fig.colorbar(sc, ax=ax, label="E")

        out_dir = os.path.join(os.path.dirname(__file__), "plots")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "band1_free.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 0)

    @unittest.skipUnless(HAS_MPL, "matplotlib not installed")
    def test_plot_band1_potential(self) -> None:
        p = cb.Params(V0=2.0, Gap=4.0 * 2.0 * math.cos(0.38 * np.pi), kL=1.0, Gmax=1, num_bands=1, mp_grid=(8, 8, 1))
        kpts = cb.monkhorst_pack_kpoints(p.mp_grid)
        eigvals, _coeffs, _G_int, _G_index = cb.solve_all_kpoints(kpts, p)
        _A, B = cb.lattice_vectors(p)
        k_cart = kpts @ B

        fig, ax = plt.subplots()
        sc = ax.scatter(k_cart[:, 0], k_cart[:, 1], c=eigvals[:, 0], s=16)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("k_x")
        ax.set_ylabel("k_y")
        ax.set_title("Band 1 (V0=2)")
        fig.colorbar(sc, ax=ax, label="E")

        out_dir = os.path.join(os.path.dirname(__file__), "plots")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "band1_V0_2.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 0)

    @unittest.skipUnless(HAS_MPL, "matplotlib not installed")
    def test_plot_bandstructure_path(self) -> None:
        p = cb.Params(V0=1.5, Gap=4.0 * 1.5 * math.cos(0.5 * np.pi), kL=1.0, Gmax=2, num_bands=6, mp_grid=(1, 1, 1))
        _A, B = cb.lattice_vectors(p)

        def kfrac_to_cart(frac: np.ndarray) -> np.ndarray:
            return frac @ B

        G_frac = np.array([0.0, 0.0, 0.0])
        X_frac = np.array([0.5, 0.0, 0.0])
        M_frac = np.array([0.5, 0.5, 0.0])
        labels = ["G", "X", "M", "G"]
        nodes = [G_frac, X_frac, M_frac, G_frac]

        nseg = 40
        kpts = []
        xvals = []
        xticks = [0.0]
        dist = 0.0
        for i in range(len(nodes) - 1):
            start = nodes[i]
            end = nodes[i + 1]
            for j in range(nseg + 1):
                t = j / nseg
                kf = (1.0 - t) * start + t * end
                if kpts:
                    dk = kfrac_to_cart(kf) - kfrac_to_cart(kpts[-1])
                    dist += float(np.linalg.norm(dk[:2]))
                kpts.append(kf)
                xvals.append(dist)
            xticks.append(dist)

        kpts = np.array(kpts)
        eigvals, _coeffs, _G_int, _G_index = cb.solve_all_kpoints(kpts, p)

        fig, ax = plt.subplots()
        for b in range(eigvals.shape[1]):
            ax.plot(xvals, eigvals[:, b], lw=1.2)
        for xc in xticks:
            ax.axvline(xc, color="0.7", lw=0.8)
        ax.set_xticks(xticks)
        ax.set_xticklabels(labels)
        ax.set_xlabel("k-path")
        ax.set_ylabel("Energy")
        ax.set_title("Band Structure (G-X-M-G)")

        out_dir = os.path.join(os.path.dirname(__file__), "plots")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "bandstructure_path.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 0)


if __name__ == "__main__":
    if "--bands" in sys.argv:
        argv = [a for a in sys.argv[1:] if a != "--bands"]
        ap = argparse.ArgumentParser()
        ap.add_argument("--V0", type=float, default=15.0)
        ap.add_argument("--thetas", type=str, default=None, help="comma-separated theta values in radians")
        ap.add_argument("--gaps", type=str, default=None, help=argparse.SUPPRESS)
        ap.add_argument("--num_bands", type=int, default=6)
        ap.add_argument("--Gmax", type=int, default=15)
        ap.add_argument("--kL", type=float, default=1.0)
        ap.add_argument("--Lz", type=float, default=30.0)
        ap.add_argument("--nseg", type=int, default=40)
        ap.add_argument("--fast", action="store_true", help="Use smaller Gmax and nseg for speed")
        ap.add_argument("--plot", action="store_true", help="Save bandstructure plot(s)")
        ap.add_argument("--outdir", default=None, help="Output directory for plots")
        args = ap.parse_args(argv)

        if args.fast:
            args.Gmax = min(args.Gmax, 10)
            args.nseg = min(args.nseg, 20)

        if args.thetas is not None:
            theta_values = [float(x.strip()) for x in args.thetas.split(",") if x.strip()]
        elif args.gaps is not None:
            theta_values = []
            for item in args.gaps.split(","):
                item = item.strip()
                if not item:
                    continue
                contrast = float(item)
                x = contrast / (4.0 * args.V0)
                if x < -1.0 - 1e-12 or x > 1.0 + 1e-12:
                    raise SystemExit("Invalid contrast: must satisfy |contrast| <= 4*V0")
                theta_values.append(math.acos(max(-1.0, min(1.0, x))))
        else:
            theta_values = [0.43 * math.pi, 0.45 * math.pi, 0.50 * math.pi]
        if args.plot and not HAS_MPL:
            raise SystemExit("matplotlib not available; cannot plot")

        for theta in theta_values:
            potential_contrast = 4.0 * args.V0 * math.cos(theta)
            p = cb.Params(
                V0=args.V0,
                Gap=potential_contrast,
                kL=args.kL,
                Lz=args.Lz,
                Gmax=args.Gmax,
                num_bands=args.num_bands,
                mp_grid=(1, 1, 1),
            )
            _A, B = cb.lattice_vectors(p)
            G_frac = np.array([0.0, 0.0, 0.0])
            X_frac = np.array([0.5, 0.0, 0.0])
            M_frac = np.array([0.5, 0.5, 0.0])
            labels = ["G", "X", "M", "G"]
            nodes = [G_frac, X_frac, M_frac, G_frac]

            kpts = []
            xvals = []
            xticks = [0.0]
            dist = 0.0
            for i in range(len(nodes) - 1):
                start = nodes[i]
                end = nodes[i + 1]
                for j in range(args.nseg + 1):
                    t = j / args.nseg
                    kf = (1.0 - t) * start + t * end
                    if kpts:
                        dk = kf @ B - np.array(kpts[-1]) @ B
                        dist += float(np.linalg.norm(dk[:2]))
                    kpts.append(kf)
                    xvals.append(dist)
                xticks.append(dist)
            kpts = np.array(kpts)

            eigvals, _coeffs, _G_int, _G_index = cb.solve_all_kpoints(kpts, p)
            print(f"V0={args.V0}, theta={theta}: eigvals shape = {eigvals.shape}")

            if args.plot:
                out_dir = (
                    args.outdir
                    if args.outdir
                    else os.path.join(os.path.dirname(__file__), "plots")
                )
                os.makedirs(out_dir, exist_ok=True)
                fig, ax = plt.subplots()
                for b in range(eigvals.shape[1]):
                    ax.plot(xvals, eigvals[:, b], lw=1.2)
                for xc in xticks:
                    ax.axvline(xc, color="0.7", lw=0.8)
                ax.set_xticks(xticks)
                ax.set_xticklabels(labels)
                ax.set_xlabel("k-path")
                ax.set_ylabel("Energy")
                ax.set_title(f"Band Structure (V0={args.V0}, theta={theta:.6f})")
                out_path = os.path.join(out_dir, f"bands_V0_{args.V0:.2f}_theta_{theta:.6f}.png")
                fig.savefig(out_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"saved: {out_path}")
        sys.exit(0)

    unittest.main()
