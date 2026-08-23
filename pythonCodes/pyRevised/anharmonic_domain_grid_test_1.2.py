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
    "states": (0, 1, 2),
    "orthogonality_penalty": 1000.0,
    "quartic_g": 0.1,
    # Both tests use the same two-hidden-layer architecture.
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
    """Quartic oscillator with parity-constrained Gaussian trial spaces."""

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
    def apply_trial(model, x, state):
        envelope = torch.exp(-0.5 * x**2)
        network_part = model(x**2)
        if state % 2 == 0:
            return envelope * network_part
        return x * envelope * network_part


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


def energy_functional(model, x, physics_model, state):
    """Rayleigh quotient in the integrated-by-parts form used by the source."""
    psi = physics_model.apply_trial(model, x, state)
    dpsi_dx = first_derivative(psi, x, create_graph=True)
    kinetic = 0.5 * torch.trapz(dpsi_dx.squeeze() ** 2, x.squeeze())
    potential = torch.trapz(
        physics_model.potential(x).squeeze() * psi.squeeze() ** 2,
        x.squeeze(),
    )
    norm = torch.trapz(psi.squeeze() ** 2, x.squeeze())
    energy = (kinetic + potential) / norm
    return energy, psi


def training_loss(model, x, physics_model, state, lower_states):
    """Energy plus overlaps with previously trained normalized lower states."""
    energy, psi = energy_functional(model, x, physics_model, state)
    if not lower_states:
        return energy, energy
    norm = torch.trapz(psi.squeeze() ** 2, x.squeeze())
    psi_normalized = psi / torch.sqrt(norm)
    penalty = torch.zeros((), device=x.device, dtype=x.dtype)
    for lower_psi in lower_states:
        overlap = torch.trapz(
            psi_normalized.squeeze() * lower_psi.squeeze(), x.squeeze()
        )
        penalty = penalty + overlap**2
    loss = energy + CONFIG["orthogonality_penalty"] * penalty
    return loss, energy


def train_state(width, physics_model, state, lower_states, label=None):
    print("=" * 72)
    suffix = f" | {label}" if label else ""
    print(
        f"Training quartic anharmonic oscillator: state n={state}, "
        f"width W={width}{suffix}"
    )
    print("=" * 72)

    model = WaveNet(width).to(device=physics_model.device, dtype=physics_model.dtype)
    x = physics_model.x

    adam = optim.Adam(model.parameters(), lr=CONFIG["adam_lr"])
    for epoch in range(CONFIG["adam_epochs"]):
        adam.zero_grad()
        loss, energy = training_loss(
            model, x, physics_model, state, lower_states
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam.step()
        if epoch % CONFIG["print_every_adam"] == 0:
            print(
                f"  [Adam]  epoch {epoch:5d} | "
                f"loss={loss.item():.12f} | E={energy.item():.12f}"
            )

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
            loss, _ = training_loss(
                model, x, physics_model, state, lower_states
            )
            loss.backward()
            return loss

        lbfgs.step(closure)
        if step % CONFIG["print_every_lbfgs"] == 0:
            loss, energy = training_loss(
                model, x, physics_model, state, lower_states
            )
            print(
                f"  [L-BFGS] step {step:4d} | "
                f"loss={loss.item():.12f} | E={energy.item():.12f}"
            )

    _, energy = training_loss(model, x, physics_model, state, lower_states)
    psi = physics_model.apply_trial(model, x, state)
    norm = torch.trapz(psi.squeeze() ** 2, x.squeeze())
    psi_normalized = (psi / torch.sqrt(norm)).detach()
    energy = float(energy.detach().cpu())
    print(f"  Final E         = {energy:.12f}")
    return model, energy, psi_normalized


def fidelity(psi_a, psi_b, x_numpy):
    """Squared overlap of two already-normalized real wave functions."""
    overlap = np.trapz(psi_a * psi_b, x_numpy)
    return float(abs(overlap) ** 2)


def evaluate_normalized_wavefunction(model, state, x_range, n_grid, device):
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
        psi = AnharmonicOscillator.apply_trial(model, x, state)
        norm = torch.trapz(psi.squeeze() ** 2, x.squeeze())
        psi = psi / torch.sqrt(norm)
    return (
        x.detach().cpu().numpy().reshape(-1),
        psi.detach().cpu().numpy().reshape(-1),
    )


def reseed(seed):
    """Reset RNGs so discretizations start from identical network weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    seed_std_text = latex_scientific(seed_std, precision=2)
    return rf"${mean_text}\pm {seed_std_text}$"


def run_discretization_study(name, cases, reference_label, device, output_dir):
    """Run grid/domain tests for states n=0,1,2 across all seeds."""
    raw_rows = []
    wavefunction_arrays = {}
    width = CONFIG["convergence_width"]
    evaluation_range = CONFIG["evaluation_range"]
    evaluation_n_grid = CONFIG["evaluation_n_grid"]
    x_evaluation = None

    for seed in CONFIG["seeds"]:
        seed_results = {}
        for label, x_range, n_grid in cases:
            physics_model = AnharmonicOscillator(device, dtype=torch.float64)
            physics_model.setup_grid(x_range=x_range, n_grid=n_grid)
            safe_label = str(label)
            for old, new in (("-", "m"), (".", "p"), ("[", ""), ("]", ""), (",", "_"), ("=", "")):
                safe_label = safe_label.replace(old, new)
            lower_states = []
            for state in CONFIG["states"]:
                # Matching states start from equal weights across discretizations.
                reseed(seed + state)
                model, energy, psi_training = train_state(
                    width,
                    physics_model,
                    state,
                    lower_states,
                    f"seed={seed}, {name}={label}, N={n_grid}, x={x_range}",
                )
                lower_states.append(psi_training)
                x_evaluation, psi_evaluation = evaluate_normalized_wavefunction(
                    model, state, evaluation_range, evaluation_n_grid, device
                )
                seed_results[(state, label)] = {
                    "n_grid": n_grid,
                    "x_min": x_range[0],
                    "x_max": x_range[1],
                    "dx": (x_range[1] - x_range[0]) / (n_grid - 1),
                    "energy": energy,
                    "psi_evaluation": psi_evaluation,
                }
                wavefunction_arrays[
                    f"psi_seed{seed}_n{state}_{safe_label}"
                ] = psi_evaluation
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        for state in CONFIG["states"]:
            reference_key = (state, reference_label)
            if reference_key not in seed_results:
                raise ValueError(
                    f"Reference case {reference_label!r} for state n={state} "
                    f"is missing from the {name} study."
                )
            reference = seed_results[reference_key]
            for label, _, _ in cases:
                result = seed_results[(state, label)]
                raw_rows.append({
                    "seed": seed,
                    "state": state,
                    "case": label,
                    "n_grid": result["n_grid"],
                    "x_min": result["x_min"],
                    "x_max": result["x_max"],
                    "dx": result["dx"],
                    "energy": result["energy"],
                    "delta_energy_from_reference": abs(
                        result["energy"] - reference["energy"]
                    ),
                    "overlap_with_reference": fidelity(
                        result["psi_evaluation"],
                        reference["psi_evaluation"],
                        x_evaluation,
                    ),
                })

    summary_rows = []
    for state in CONFIG["states"]:
        for label, _, _ in cases:
            case_rows = [
                row for row in raw_rows
                if row["state"] == state and row["case"] == label
            ]
            energy_mean, energy_seed_std = sample_stats(
                [row["energy"] for row in case_rows]
            )
            delta_mean, delta_seed_std = sample_stats(
                [row["delta_energy_from_reference"] for row in case_rows]
            )
            overlap_mean, overlap_seed_std = sample_stats(
                [row["overlap_with_reference"] for row in case_rows]
            )
            first = case_rows[0]
            summary_rows.append({
                "state": state,
                "case": label,
                "n_grid": first["n_grid"],
                "x_min": first["x_min"],
                "x_max": first["x_max"],
                "dx": first["dx"],
                "energy_mean": energy_mean,
                "energy_seed_std": energy_seed_std,
                "delta_energy_mean": delta_mean,
                "delta_energy_seed_std": delta_seed_std,
                "overlap_mean": overlap_mean,
                "overlap_seed_std": overlap_seed_std,
            })

    raw_path = output_dir / f"anharmonic_{name}_convergence_by_seed.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_path = output_dir / f"anharmonic_{name}_convergence_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    wavefunction_arrays["x_evaluation"] = x_evaluation
    npz_path = output_dir / f"anharmonic_{name}_common_grid_wavefunctions_by_seed.npz"
    np.savez(npz_path, **wavefunction_arrays)

    print(f"\n{name} convergence (fixed network width W={width})")
    print(
        f"Common overlap grid: x in {evaluation_range}, "
        f"N_eval={evaluation_n_grid}; reference={reference_label}"
    )
    print(
        f"Paper-ready LaTeX rows from seeds {CONFIG['seeds']} "
        "(sample standard deviation, ddof=1)"
    )
    latex_rows = [
        r"State $n$ & Case & $E$ (mean $\pm$ seed std) & "
        r"$|\Delta E_{\rm ref}|$ (mean $\pm$ seed std) & "
        r"$F_{\rm ref}$ (mean $\pm$ seed std) \\"
    ]
    for row in summary_rows:
        energy_cell = latex_mean_pm(
            row["energy_mean"], row["energy_seed_std"], ".10f"
        )
        delta_cell = latex_mean_pm(
            row["delta_energy_mean"], row["delta_energy_seed_std"], "scientific"
        )
        overlap_cell = latex_mean_pm(
            row["overlap_mean"], row["overlap_seed_std"], ".10f"
        )
        latex_rows.append(
            f'{row["state"]} & {row["case"]} & '
            f'{energy_cell} & {delta_cell} & '
            f'{overlap_cell} ' + r"\\"
        )
    for latex_row in latex_rows:
        print(latex_row)

    latex_path = output_dir / f"anharmonic_{name}_convergence_latex_rows.tex"
    with latex_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "% Mean \\pm sample standard deviation over seeds "
            f"{CONFIG['seeds']} (ddof=1).\n"
        )
        handle.write("\n".join(latex_rows) + "\n")

    print(f"Per-seed CSV saved to: {raw_path}")
    print(f"Summary CSV saved to: {summary_path}")
    print(f"Common-grid wave functions saved to: {npz_path}")
    print(f"Paper-ready LaTeX rows saved to: {latex_path}")
    return summary_rows, latex_rows


def print_all_final_results(all_results):
    """Print every grid/domain summary again after all calculations finish."""
    print("\n" + "=" * 88)
    print("FINAL CONSOLIDATED RESULTS FOR STATES n=0, 1, AND 2")
    print("=" * 88)
    for study_name, summary_rows, latex_rows in all_results:
        print(f"\n[{study_name.upper()} CONVERGENCE]")
        for row in summary_rows:
            print(
                f'n={row["state"]} | case={row["case"]} | '
                f'E={row["energy_mean"]:.10f} +/- '
                f'{row["energy_seed_std"]:.2e} | '
                f'|Delta E_ref|={row["delta_energy_mean"]:.6e} +/- '
                f'{row["delta_energy_seed_std"]:.2e} | '
                f'F_ref={row["overlap_mean"]:.10f} +/- '
                f'{row["overlap_seed_std"]:.2e}'
            )
        print("\nLaTeX rows:")
        for latex_row in latex_rows:
            print(latex_row)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adam-epochs", type=int, default=CONFIG["adam_epochs"])
    parser.add_argument("--lbfgs-steps", type=int, default=CONFIG["lbfgs_steps"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(CONFIG["seeds"]))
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
    parser.add_argument(
        "--orthogonality-penalty",
        type=float,
        default=CONFIG["orthogonality_penalty"],
    )
    return parser.parse_args()


def main():
    args = parse_args()
    CONFIG["adam_epochs"] = args.adam_epochs
    CONFIG["lbfgs_steps"] = args.lbfgs_steps
    CONFIG["seeds"] = tuple(args.seeds)
    CONFIG["grid_sizes"] = tuple(args.grid_sizes)
    CONFIG["evaluation_n_grid"] = args.evaluation_n_grid
    CONFIG["convergence_width"] = args.convergence_width
    CONFIG["orthogonality_penalty"] = args.orthogonality_penalty
    if len(CONFIG["seeds"]) < 2:
        raise ValueError(
            "At least two seeds are required for a sample standard deviation."
        )

    global DEVICE
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {DEVICE}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Configuration: {CONFIG}")

    started = time.time()
    output_dir = Path(__file__).resolve().parent
    all_results = []
    if args.study in ("all", "grid"):
        grid_cases = [
            (f"N={n_grid}", CONFIG["x_range"], n_grid)
            for n_grid in CONFIG["grid_sizes"]
        ]
        summary_rows, latex_rows = run_discretization_study(
            "grid", grid_cases, "N=1000", DEVICE, output_dir
        )
        all_results.append(("grid", summary_rows, latex_rows))

    if args.study in ("all", "domain"):
        domain_cases = [
            (f"[{x_min:g},{x_max:g}]", (x_min, x_max), n_grid)
            for x_min, x_max, n_grid in CONFIG["domain_cases"]
        ]
        summary_rows, latex_rows = run_discretization_study(
            "domain", domain_cases, "[-6,6]", DEVICE, output_dir
        )
        all_results.append(("domain", summary_rows, latex_rows))
    print_all_final_results(all_results)
    print(f"Total runtime: {time.time() - started:.2f} s")


if __name__ == "__main__":
    main()
