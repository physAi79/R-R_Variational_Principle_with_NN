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
    "seeds": (144, 277, 4566),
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


def energy_and_hamiltonian_std(model, x, physics_model):
    """Compute E and sigma_H = sqrt(<(H-E)^2>)."""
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
    hamiltonian_std = torch.sqrt(torch.clamp(variance, min=0.0))

    psi_normalized = psi / torch.sqrt(norm)
    return (
        float(energy.detach().cpu()),
        float(hamiltonian_std.detach().cpu()),
        psi_normalized.detach().cpu().numpy().reshape(-1),
    )


def train_ground_state(width, physics_model, seed):
    print("=" * 72)
    print(f"Training quartic anharmonic oscillator: seed={seed}, width W={width}")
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

    energy, hamiltonian_std, psi = energy_and_hamiltonian_std(
        model, x, physics_model
    )
    print(f"  Final E         = {energy:.12f}")
    print(f"  Hamiltonian std = {hamiltonian_std:.12e}")
    return model, energy, hamiltonian_std, psi


def fidelity(psi_a, psi_b, x_numpy):
    """Squared overlap of two already-normalized real wave functions."""
    overlap = np.trapz(psi_a * psi_b, x_numpy)
    return float(abs(overlap) ** 2)


def sample_stats(values):
    """Return mean and sample standard deviation across seeds (ddof=1)."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        raise ValueError(
            "At least two seeds are required for a sample standard deviation."
        )
    return float(np.mean(values)), float(np.std(values, ddof=1))


def latex_scientific(value, precision=2):
    """Format a floating-point value as LaTeX scientific notation."""
    if value == 0.0:
        return "0"
    mantissa, exponent = f"{value:.{precision}e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def latex_mean_pm(mean, seed_std, mean_style):
    """Return a paper-ready LaTeX mean plus/minus seed-std cell."""
    if mean_style == "scientific":
        mean_text = latex_scientific(mean, precision=6)
    else:
        mean_text = format(mean, mean_style)
    return rf"${mean_text}\pm {latex_scientific(seed_std, precision=2)}$"


def save_results(raw_rows, summary_rows, wavefunctions, x_numpy, output_dir):
    raw_path = output_dir / "anharmonic_W_convergence_by_seed.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "seed", "width", "energy", "hamiltonian_std", "fidelity_to_next"
            ],
        )
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_path = output_dir / "anharmonic_W_convergence_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "width", "energy_mean", "energy_seed_std",
                "hamiltonian_std_mean", "hamiltonian_std_seed_std",
                "fidelity_mean", "fidelity_seed_std",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    npz_path = output_dir / "anharmonic_W_wavefunctions_by_seed.npz"
    arrays = {"x": x_numpy}
    arrays.update({
        f"psi_seed{seed}_W{width}": psi
        for (seed, width), psi in wavefunctions.items()
    })
    np.savez(npz_path, **arrays)

    print(
        "\nPaper-ready LaTeX rows from seeds "
        f"{CONFIG['seeds']} (sample standard deviation, ddof=1)"
    )
    latex_rows = [
        r"Network width $W$ & $E_\theta$ (mean $\pm$ seed std) & "
        r"$\sigma_H$ (mean $\pm$ seed std) & "
        r"$F_{W,2W}$ (mean $\pm$ seed std) \\"
    ]
    for row in summary_rows:
        energy_cell = latex_mean_pm(
            row["energy_mean"], row["energy_seed_std"], ".10f"
        )
        hamiltonian_std_cell = latex_mean_pm(
            row["hamiltonian_std_mean"],
            row["hamiltonian_std_seed_std"],
            "scientific",
        )
        fidelity_cell = latex_mean_pm(
            row["fidelity_mean"], row["fidelity_seed_std"], ".10f"
        )
        latex_rows.append(
            f'{row["width"]} & {energy_cell} & {hamiltonian_std_cell} & '
            f'{fidelity_cell} ' + r"\\"
        )
    for latex_row in latex_rows:
        print(latex_row)

    latex_path = output_dir / "anharmonic_W_convergence_latex_rows.tex"
    with latex_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "% Mean \\pm sample standard deviation over seeds "
            f"{CONFIG['seeds']} (ddof=1).\n"
        )
        handle.write("\n".join(latex_rows) + "\n")

    print(f"\nPer-seed CSV saved to: {raw_path}")
    print(f"Summary CSV saved to: {summary_path}")
    print(f"Wave functions saved to: {npz_path}")
    print(f"Paper-ready LaTeX rows saved to: {latex_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adam-epochs", type=int, default=CONFIG["adam_epochs"])
    parser.add_argument("--lbfgs-steps", type=int, default=CONFIG["lbfgs_steps"])
    parser.add_argument("--n-grid", type=int, default=CONFIG["n_grid"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(CONFIG["seeds"]))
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
    CONFIG["seeds"] = tuple(args.seeds)
    if len(CONFIG["seeds"]) < 2:
        raise ValueError(
            "At least two seeds are required for a sample standard deviation."
        )
    required_widths = set(CONFIG["reported_widths"]) | {
        2 * width for width in CONFIG["reported_widths"]
    }
    missing_widths = required_widths - set(CONFIG["network_widths"])
    if missing_widths:
        raise ValueError(
            "The convergence table requires widths "
            f"{sorted(required_widths)}; missing {sorted(missing_widths)}."
        )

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
    for seed in CONFIG["seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for width in CONFIG["network_widths"]:
            _, energy, hamiltonian_std, psi = train_ground_state(
                width, physics_model, seed
            )
            results[(seed, width)] = {
                "energy": energy,
                "hamiltonian_std": hamiltonian_std,
            }
            wavefunctions[(seed, width)] = psi
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_rows = []
    trained_widths = set(CONFIG["network_widths"])
    reported_widths = [
        width for width in CONFIG["reported_widths"] if width in trained_widths
    ]
    for seed in CONFIG["seeds"]:
        for width in reported_widths:
            comparison_width = 2 * width
            next_fidelity = fidelity(
                wavefunctions[(seed, width)],
                wavefunctions[(seed, comparison_width)],
                x_numpy,
            )
            raw_rows.append({
                "seed": seed,
                "width": width,
                "energy": results[(seed, width)]["energy"],
                "hamiltonian_std": results[(seed, width)]["hamiltonian_std"],
                "fidelity_to_next": next_fidelity,
            })

    summary_rows = []
    for width in reported_widths:
        width_rows = [row for row in raw_rows if row["width"] == width]
        energy_mean, energy_seed_std = sample_stats(
            [row["energy"] for row in width_rows]
        )
        hamiltonian_std_mean, hamiltonian_std_seed_std = sample_stats(
            [row["hamiltonian_std"] for row in width_rows]
        )
        fidelity_mean, fidelity_seed_std = sample_stats(
            [row["fidelity_to_next"] for row in width_rows]
        )
        summary_rows.append({
            "width": width,
            "energy_mean": energy_mean,
            "energy_seed_std": energy_seed_std,
            "hamiltonian_std_mean": hamiltonian_std_mean,
            "hamiltonian_std_seed_std": hamiltonian_std_seed_std,
            "fidelity_mean": fidelity_mean,
            "fidelity_seed_std": fidelity_seed_std,
        })

    output_dir = Path(__file__).resolve().parent
    save_results(raw_rows, summary_rows, wavefunctions, x_numpy, output_dir)
    print(f"Total runtime: {time.time() - started:.2f} s")


if __name__ == "__main__":
    main()
