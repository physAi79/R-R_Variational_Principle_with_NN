"""Quartic anharmonic-oscillator convergence study.

This script adapts the variational neural-network algorithm in
``energy_functional_model_gpu_first_ok_1.1.py`` to

    H = -1/2 d^2/dx^2 + 1/2 x^2 + 0.1 x^4.

Only the even-parity ground state is trained.  Networks with widths 32, 64,
128, and 256 are trained so that the cross-network fidelity F_{W,2W} can be
reported for W=32, 64, and 128.  Results for these three reported widths are
printed in LaTeX-table form and saved to CSV/NPZ files beside this script.
"""

import argparse
import csv
import os
import random
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


CONFIG = {
    "x_range": (-6.0, 6.0),
    "n_grid": 1000,
    "quartic_g": 0.1,
    # W=256 is required as the comparison network for F_{128,256}.
    "network_widths": (32, 64, 128, 256),
    "reported_widths": (32, 64, 128),
    # Two hidden layers, consistent with the manuscript convergence study.
    "net_depth": 2,
    "adam_epochs": 15000,
    "adam_lr": 1.0e-4,
    "lbfgs_steps": 100,
    "lbfgs_lr": 0.5,
    "print_every_adam": 500,
    "print_every_lbfgs": 5,
    "seed": 0,
}


class AnharmonicOscillator:
    """Quartic oscillator with the even Gaussian-envelope trial space."""

    def __init__(self, device, dtype=torch.float64):
        self.device = device
        self.dtype = dtype
        self.x = None

    def setup_grid(self):
        x_min, x_max = CONFIG["x_range"]
        self.x = torch.linspace(
            x_min,
            x_max,
            CONFIG["n_grid"],
            device=self.device,
            dtype=self.dtype,
        ).view(-1, 1)
        self.x.requires_grad_(True)
        return self.x

    @staticmethod
    def potential(x):
        return 0.5 * x**2 + CONFIG["quartic_g"] * x**4

    @staticmethod
    def apply_boundary(model, x):
        # Even-parity form used for the harmonic oscillator in the source code.
        return torch.exp(-0.5 * x**2) * model(x**2)


class WaveNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        depth = CONFIG["net_depth"]
        layers = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)


def first_derivative(y, x, create_graph=True):
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=True,
    )[0]


def energy_functional(model, x, physics_model):
    """Rayleigh quotient in the integrated-by-parts form used by the source."""
    psi = physics_model.apply_boundary(model, x)
    dpsi_dx = first_derivative(psi, x, create_graph=True)
    kinetic = 0.5 * torch.trapz(dpsi_dx.squeeze() ** 2, x.squeeze())
    potential = torch.trapz(
        physics_model.potential(x).squeeze() * psi.squeeze() ** 2,
        x.squeeze(),
    )
    norm = torch.trapz(psi.squeeze() ** 2, x.squeeze())
    energy = (kinetic + potential) / norm
    return energy, psi


def normalized_wavefunction(model, x, physics_model):
    psi = physics_model.apply_boundary(model, x)
    norm = torch.trapz(psi.squeeze() ** 2, x.squeeze())
    return psi / torch.sqrt(norm)


def energy_and_variance(model, x, physics_model):
    """Compute E and sigma_H^2 = ||(H-E)psi||^2 / ||psi||^2."""
    psi = physics_model.apply_boundary(model, x)
    dpsi_dx = first_derivative(psi, x, create_graph=True)
    d2psi_dx2 = first_derivative(dpsi_dx, x, create_graph=False)

    norm = torch.trapz(psi.squeeze() ** 2, x.squeeze())
    kinetic = 0.5 * torch.trapz(dpsi_dx.squeeze() ** 2, x.squeeze())
    potential = torch.trapz(
        physics_model.potential(x).squeeze() * psi.squeeze() ** 2,
        x.squeeze(),
    )
    energy = (kinetic + potential) / norm

    h_psi = -0.5 * d2psi_dx2 + physics_model.potential(x) * psi
    residual = h_psi - energy.detach() * psi
    variance = torch.trapz(residual.squeeze() ** 2, x.squeeze()) / norm

    psi_normalized = psi / torch.sqrt(norm)
    return (
        float(energy.detach().cpu()),
        float(variance.detach().cpu()),
        psi_normalized.detach().cpu().numpy().reshape(-1),
    )


def train_ground_state(width, physics_model):
    print("=" * 72)
    print(f"Training quartic anharmonic oscillator: width W={width}")
    print("=" * 72)

    model = WaveNet(width).to(device=physics_model.device, dtype=physics_model.dtype)
    x = physics_model.x

    adam = optim.Adam(model.parameters(), lr=CONFIG["adam_lr"])
    for epoch in range(CONFIG["adam_epochs"]):
        adam.zero_grad()
        energy, _ = energy_functional(model, x, physics_model)
        energy.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam.step()
        if epoch % CONFIG["print_every_adam"] == 0:
            print(f"  [Adam]  epoch {epoch:5d} | E={energy.item():.12f}")

    lbfgs = optim.LBFGS(
        model.parameters(),
        lr=CONFIG["lbfgs_lr"],
        max_iter=10,
        max_eval=15,
        tolerance_grad=1.0e-9,
        tolerance_change=1.0e-11,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    for step in range(CONFIG["lbfgs_steps"]):
        def closure():
            lbfgs.zero_grad()
            energy, _ = energy_functional(model, x, physics_model)
            energy.backward()
            return energy

        lbfgs.step(closure)
        if step % CONFIG["print_every_lbfgs"] == 0:
            energy, _ = energy_functional(model, x, physics_model)
            print(f"  [L-BFGS] step {step:4d} | E={energy.item():.12f}")

    energy, variance, psi = energy_and_variance(model, x, physics_model)
    print(f"  Final E         = {energy:.12f}")
    print(f"  Energy variance = {variance:.12e}")
    return model, energy, variance, psi


def fidelity(psi_a, psi_b, x_numpy):
    """Squared overlap of two already-normalized real wave functions."""
    overlap = np.trapz(psi_a * psi_b, x_numpy)
    return float(abs(overlap) ** 2)


def save_results(rows, wavefunctions, x_numpy, output_dir):
    csv_path = output_dir / "anharmonic_network_convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["width", "energy", "energy_variance", "fidelity_to_next"],
        )
        writer.writeheader()
        writer.writerows(rows)

    npz_path = output_dir / "anharmonic_network_wavefunctions.pdf"
    arrays = {"x": x_numpy}
    arrays.update({f"psi_W{width}": psi for width, psi in wavefunctions.items()})
    np.savez(npz_path, **arrays)

    print("\nLaTeX table rows")
    print(r"Network width $W$ & $E_\theta$ & $\sigma_H^2$ & $F_{W,2W}$ \\")
    for row in rows:
        fidelity_text = (
            "---" if row["fidelity_to_next"] is None
            else f'{row["fidelity_to_next"]:.10f}'
        )
        print(
            f'{row["width"]} & {row["energy"]:.10f} & '
            f'{row["energy_variance"]:.6e} & {fidelity_text} ' + r"\\"
        )
    print(f"\nCSV saved to: {csv_path}")
    print(f"Wave functions saved to: {npz_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adam-epochs", type=int, default=CONFIG["adam_epochs"])
    parser.add_argument("--lbfgs-steps", type=int, default=CONFIG["lbfgs_steps"])
    parser.add_argument("--n-grid", type=int, default=CONFIG["n_grid"])
    parser.add_argument(
        "--widths",
        type=int,
        nargs="+",
        default=list(CONFIG["network_widths"]),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    CONFIG["adam_epochs"] = args.adam_epochs
    CONFIG["lbfgs_steps"] = args.lbfgs_steps
    CONFIG["n_grid"] = args.n_grid
    CONFIG["network_widths"] = tuple(args.widths)

    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CONFIG["seed"])

    global DEVICE
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {DEVICE}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Configuration: {CONFIG}")

    physics_model = AnharmonicOscillator(DEVICE, dtype=torch.float64)
    physics_model.setup_grid()
    x_numpy = physics_model.x.detach().cpu().numpy().reshape(-1)

    results = {}
    wavefunctions = {}
    started = time.time()
    for width in CONFIG["network_widths"]:
        _, energy, variance, psi = train_ground_state(width, physics_model)
        results[width] = {"energy": energy, "variance": variance}
        wavefunctions[width] = psi
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = []
    trained_widths = set(CONFIG["network_widths"])
    reported_widths = [
        width for width in CONFIG["reported_widths"] if width in trained_widths
    ]
    for width in reported_widths:
        comparison_width = 2 * width
        next_fidelity = None
        if comparison_width in trained_widths:
            next_fidelity = fidelity(
                wavefunctions[width], wavefunctions[comparison_width], x_numpy
            )
        rows.append(
            {
                "width": width,
                "energy": results[width]["energy"],
                "energy_variance": results[width]["variance"],
                "fidelity_to_next": next_fidelity,
            }
        )

    output_dir = Path(__file__).resolve().parent
    save_results(rows, wavefunctions, x_numpy, output_dir)
    print(f"Total runtime: {time.time() - started:.2f} s")


if __name__ == "__main__":
    main()
