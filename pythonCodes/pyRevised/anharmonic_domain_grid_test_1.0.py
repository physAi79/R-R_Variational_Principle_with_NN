"""Quartic anharmonic-oscillator convergence studies.

This script adapts the variational neural-network algorithm in
``energy_functional_model_gpu_first_ok_1.1.py`` to

    H = -1/2 d^2/dx^2 + 1/2 x^2 + 0.1 x^4.

The script performs only two numerical tests: a spatial-grid convergence test
on [-6,6] and a computational-domain convergence test at nearly fixed grid
spacing. In both tests, trained wave functions are compared on the same dense
evaluation grid over [-6,6]. Results are printed and saved beside this script.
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
    "grid_sizes": (1000, 2000, 3000),
    "domain_cases": ((-4.0, 4.0, 667), (-6.0, 6.0, 1000), (-8.0, 8.0, 1333)),
    # Common high-density grid used for both cross-grid and cross-domain overlaps.
    "evaluation_range": (-6.0, 6.0),
    "evaluation_n_grid": 6001,
    "convergence_width": 128,
    "quartic_g": 0.1,
    # Both tests use the same two-hidden-layer architecture.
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

    def setup_grid(self, x_range, n_grid):
        x_min, x_max = x_range
        self.x = torch.linspace(
            x_min,
            x_max,
            n_grid,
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


def train_ground_state(width, physics_model, label=None):
    print("=" * 72)
    suffix = f" | {label}" if label else ""
    print(f"Training quartic anharmonic oscillator: width W={width}{suffix}")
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

    energy, _ = energy_functional(model, x, physics_model)
    energy = float(energy.detach().cpu())
    print(f"  Final E         = {energy:.12f}")
    return model, energy


def fidelity(psi_a, psi_b, x_numpy):
    """Squared overlap of two already-normalized real wave functions."""
    overlap = np.trapz(psi_a * psi_b, x_numpy)
    return float(abs(overlap) ** 2)


def evaluate_normalized_wavefunction(model, x_range, n_grid, device):
    """Evaluate and normalize a trained model on a common comparison grid."""
    x = torch.linspace(
        x_range[0],
        x_range[1],
        n_grid,
        device=device,
        dtype=torch.float64,
    ).view(-1, 1)
    model.eval()
    with torch.no_grad():
        psi = AnharmonicOscillator.apply_boundary(model, x)
        norm = torch.trapz(psi.squeeze() ** 2, x.squeeze())
        psi = psi / torch.sqrt(norm)
    return (
        x.detach().cpu().numpy().reshape(-1),
        psi.detach().cpu().numpy().reshape(-1),
    )


def reseed(seed=None):
    """Reset RNGs so discretizations start from identical network weights."""
    seed = CONFIG["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_discretization_study(name, cases, reference_label, device, output_dir):
    """Train discretization cases and compare them on one common dense grid."""
    trained_cases = []
    width = CONFIG["convergence_width"]
    evaluation_range = CONFIG["evaluation_range"]
    evaluation_n_grid = CONFIG["evaluation_n_grid"]
    for label, x_range, n_grid in cases:
        reseed()
        physics_model = AnharmonicOscillator(device, dtype=torch.float64)
        physics_model.setup_grid(x_range=x_range, n_grid=n_grid)
        model, energy = train_ground_state(
            width, physics_model, f"{name}={label}, N={n_grid}, x={x_range}"
        )
        x_evaluation, psi_evaluation = evaluate_normalized_wavefunction(
            model, evaluation_range, evaluation_n_grid, device
        )
        trained_cases.append({
            "case": label,
            "n_grid": n_grid,
            "x_min": x_range[0],
            "x_max": x_range[1],
            "dx": (x_range[1] - x_range[0]) / (n_grid - 1),
            "energy": energy,
            "psi_evaluation": psi_evaluation,
        })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    reference = next(
        (case for case in trained_cases if case["case"] == reference_label), None
    )
    if reference is None:
        raise ValueError(
            f"Reference case {reference_label!r} is missing from the {name} study."
        )

    rows = []
    wavefunction_arrays = {"x_evaluation": x_evaluation}
    for case in trained_cases:
        rows.append({
            "case": case["case"],
            "n_grid": case["n_grid"],
            "x_min": case["x_min"],
            "x_max": case["x_max"],
            "dx": case["dx"],
            "energy": case["energy"],
            "delta_energy_from_reference": abs(
                case["energy"] - reference["energy"]
            ),
            "overlap_with_reference": fidelity(
                case["psi_evaluation"],
                reference["psi_evaluation"],
                x_evaluation,
            ),
        })
        safe_label = str(case["case"])
        for old, new in (("-", "m"), (".", "p"), ("[", ""), ("]", ""), (",", "_"), ("=", "")):
            safe_label = safe_label.replace(old, new)
        wavefunction_arrays[f"psi_{safe_label}"] = case["psi_evaluation"]

    csv_path = output_dir / f"anharmonic_{name}_convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    npz_path = output_dir / f"anharmonic_{name}_common_grid_wavefunctions.npz"
    np.savez(npz_path, **wavefunction_arrays)
    print(f"\n{name} convergence (fixed network width W={width})")
    print(
        f"Common overlap grid: x in {evaluation_range}, "
        f"N_eval={evaluation_n_grid}; reference={reference_label}"
    )
    print("Case | N | dx | E | |Delta E_ref| | F_ref")
    for row in rows:
        print(
            f'{row["case"]} | {row["n_grid"]} | {row["dx"]:.6e} | '
            f'{row["energy"]:.10f} | '
            f'{row["delta_energy_from_reference"]:.3e} | '
            f'{row["overlap_with_reference"]:.10f}'
        )
    print(f"CSV saved to: {csv_path}")
    print(f"Common-grid wave functions saved to: {npz_path}")
    return


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adam-epochs", type=int, default=CONFIG["adam_epochs"])
    parser.add_argument("--lbfgs-steps", type=int, default=CONFIG["lbfgs_steps"])
    parser.add_argument(
        "--study", choices=("all", "grid", "domain"), default="all",
        help="Run both tests or only the grid/domain test (default: all).",
    )
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=list(CONFIG["grid_sizes"]))
    parser.add_argument(
        "--evaluation-n-grid",
        type=int,
        default=CONFIG["evaluation_n_grid"],
        help="Number of points on the common overlap grid [-6,6].",
    )
    parser.add_argument("--convergence-width", type=int, default=CONFIG["convergence_width"])
    return parser.parse_args()


def main():
    args = parse_args()
    CONFIG["adam_epochs"] = args.adam_epochs
    CONFIG["lbfgs_steps"] = args.lbfgs_steps
    CONFIG["grid_sizes"] = tuple(args.grid_sizes)
    CONFIG["evaluation_n_grid"] = args.evaluation_n_grid
    CONFIG["convergence_width"] = args.convergence_width

    reseed()

    global DEVICE
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {DEVICE}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Configuration: {CONFIG}")

    started = time.time()
    output_dir = Path(__file__).resolve().parent
    if args.study in ("all", "grid"):
        grid_cases = [
            (f"N={n_grid}", CONFIG["x_range"], n_grid)
            for n_grid in CONFIG["grid_sizes"]
        ]
        run_discretization_study(
            "grid", grid_cases, "N=1000", DEVICE, output_dir
        )

    if args.study in ("all", "domain"):
        domain_cases = [
            (f"[{x_min:g},{x_max:g}]", (x_min, x_max), n_grid)
            for x_min, x_max, n_grid in CONFIG["domain_cases"]
        ]
        run_discretization_study(
            "domain", domain_cases, "[-6,6]", DEVICE, output_dir
        )
    print(f"Total runtime: {time.time() - started:.2f} s")


if __name__ == "__main__":
    main()
