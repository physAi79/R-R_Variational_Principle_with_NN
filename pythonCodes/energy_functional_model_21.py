'''
21 版本，比20版本，多了波函数的相对误差，以及节点数是否正确，以及节点位置误差

'''
# ===================== 修复 OMP 冲突 =====================
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ======================================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# 解决 Linux 中文显示
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# ✅ 全局配置文件
# ============================================================
CONFIG = {
    "hbar": 1.0,
    "mass": 1.0,
    "harmonic_k": 1.0,
    "harmonic_x_range": (-6.0, 6.0),
    "harmonic_N_grid": 1000,
    "square_well_L": 1.0,
    "square_well_N_grid": 1000,
    "net_hidden_dim": 64,
    "net_depth": 4,
    "adam_epochs": 15000,
    "adam_lr": 1e-4,
    "lbfgs_steps": 100,
    "lbfgs_lr": 0.5,
    "ortho_weight": 1000.0,
    "print_every_adam": 500,
    "print_every_lbfgs": 5,
    "num_states": 4
}

# ============================================================
# 模型基类
# ============================================================
class QuantumModel:
    def __init__(self):
        self.x = None
        self.dx = None
        self.N = None

    def setup_grid(self):
        raise NotImplementedError

    def potential(self, x):
        raise NotImplementedError

    def exact_energy(self, n):
        raise NotImplementedError

    def exact_wavefunction(self, x, n):
        raise NotImplementedError

    def apply_boundary(self, model, x):
        raise NotImplementedError

    def exact_nodes(self, n):
        """
        返回第 n 个本征态的解析节点位置列表。
        子类可选择性重写，若未重写则返回 None 表示未实现。
        """
        return None

# ============================================================
# 简谐振子
# ============================================================
class HarmonicOscillator(QuantumModel):
    def __init__(self):
        super().__init__()
        self.k = CONFIG["harmonic_k"]
        self.omega = np.sqrt(self.k / CONFIG["mass"])

    def setup_grid(self):
        self.N = CONFIG["harmonic_N_grid"]
        x_min, x_max = CONFIG["harmonic_x_range"]
        self.x = torch.linspace(x_min, x_max, self.N, device=device).view(-1, 1)
        self.x.requires_grad_(True)
        self.dx = (x_max - x_min) / (self.N - 1)
        return self.x, self.dx

    def potential(self, x):
        return 0.5 * self.k * x**2

    def exact_energy(self, n):
        return (n + 0.5) * CONFIG["hbar"] * self.omega

    def exact_wavefunction(self, x, n):
        x_np = x.detach().cpu().numpy().flatten()
        gauss = np.exp(-0.5 * x_np**2)
        if n == 0:
            psi = gauss
        elif n == 1:
            psi = x_np * gauss
        elif n == 2:
            psi = (2 * x_np**2 - 1.0) * gauss
        elif n == 3:
            psi = (2 * x_np**3 - 3.0 * x_np) * gauss
        else:
            raise NotImplementedError("只支持 n=0,1,2,3")
        norm = np.sqrt(np.trapz(psi**2, x_np))
        return psi / norm

    def exact_nodes(self, n):
        """
        简谐振子第 n 个态的解析节点位置。
        n=0: 无节点
        n=1: x=0
        n=2: x=±1/sqrt(2)
        n=3: x=0, x=±sqrt(3/2)
        """
        if n == 0:
            return np.array([])
        elif n == 1:
            return np.array([0.0])
        elif n == 2:
            return np.array([-1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)])
        elif n == 3:
            return np.array([-np.sqrt(1.5), 0.0, np.sqrt(1.5)])
        else:
            return None

    def apply_boundary(self, model, x):
        f = model(x)
        envelope = torch.exp(-0.5 * x**2)
        return envelope * f

# ============================================================
# 无限深方势阱
# ============================================================
class InfiniteSquareWell(QuantumModel):
    def __init__(self):
        super().__init__()
        self.L = CONFIG["square_well_L"]

    def setup_grid(self):
        self.N = CONFIG["square_well_N_grid"]
        self.x = torch.linspace(0, self.L, self.N, device=device).view(-1, 1)
        self.x.requires_grad_(True)
        self.dx = self.L / (self.N - 1)
        return self.x, self.dx

    def potential(self, x):
        return torch.zeros_like(x)

    def exact_energy(self, n):
        return (np.pi**2 * CONFIG["hbar"]**2 * (n + 1)**2) / \
               (2 * CONFIG["mass"] * self.L**2)

    def exact_wavefunction(self, x, n):
        x_np = x.detach().cpu().numpy().flatten()
        n_phys = n + 1
        psi = np.sqrt(2 / self.L) * np.sin(n_phys * np.pi * x_np / self.L)
        return psi

    def exact_nodes(self, n):
        """
        无限深方势阱第 n 个态的内部节点位置。
        第 n 个态有 n 个内部节点，位于
            x_k = k * L / (n+1),  k = 1, 2, ..., n
        """
        n_phys = n + 1
        nodes = [k * self.L / n_phys for k in range(1, n_phys)]
        return np.array(nodes)

    def apply_boundary(self, model, x):
        f = model(x)
        boundary = x * (self.L - x)
        boundary = boundary / (self.L / 2) ** 2
        return f * boundary

# ============================================================
# 神经网络
# ============================================================
class WaveNet(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = CONFIG["net_hidden_dim"]
        depth = CONFIG["net_depth"]

        layers = []
        layers.append(nn.Linear(1, hidden_dim))
        layers.append(nn.Tanh())
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)

# ============================================================
# 能量泛函
# ============================================================
def energy_functional(model, x, physics_model):
    psi = physics_model.apply_boundary(model, x)
    dpsi_dx = torch.autograd.grad(
        outputs=psi, inputs=x,
        grad_outputs=torch.ones_like(psi),
        create_graph=True, retain_graph=True
    )[0]
    kinetic = 0.5 * torch.trapz(dpsi_dx**2, x, dim=0)
    V = physics_model.potential(x)
    potential = torch.trapz(V * psi**2, x, dim=0)
    norm = torch.trapz(psi**2, x, dim=0)
    energy = (kinetic + potential) / norm
    return energy, psi

# ============================================================
# 辅助函数一：波函数 L2 相对误差
# ============================================================
def compute_wavefunction_relative_error(psi_nn, psi_ex, x_np):
    """
    计算波函数 L2 相对误差：
        epsilon_rel = || psi_nn - psi_ex ||_2 / || psi_ex ||_2
    其中范数由数值积分定义。
    """
    diff = psi_nn - psi_ex
    numerator   = np.sqrt(np.trapz(diff**2,    x_np))
    denominator = np.sqrt(np.trapz(psi_ex**2,  x_np))
    if denominator < 1e-14:
        return np.inf
    return numerator / denominator

# ============================================================
# 辅助函数二：从数值波函数中检测节点（过零点）
# ============================================================
def find_numerical_nodes(psi_np, x_np):
    """
    通过相邻点符号变化检测数值波函数的内部节点。
    对每对相邻点 (i, i+1)，若 psi[i]*psi[i+1] < 0，
    则用线性插值估计过零点位置。
    返回节点位置的 numpy 数组。
    """
    nodes = []
    for i in range(len(psi_np) - 1):
        if psi_np[i] * psi_np[i + 1] < 0:
            # 线性插值
            x_node = x_np[i] - psi_np[i] * (x_np[i + 1] - x_np[i]) / \
                     (psi_np[i + 1] - psi_np[i])
            nodes.append(x_node)
    return np.array(nodes)

# ============================================================
# 辅助函数三：节点数检查与节点位置误差
# ============================================================
def compute_node_error(psi_nn, x_np, physics_model, n):
    """
    检查神经网络波函数的节点数是否正确，
    并计算节点位置误差（若节点数一致）。

    返回：
        node_count_correct : bool
            神经网络节点数是否与解析值一致。
        n_nodes_nn         : int
            神经网络波函数检测到的节点数。
        n_nodes_exact      : int
            解析波函数的节点数。
        node_pos_error     : float 或 None
            最大节点位置误差（仅在节点数一致时计算），
            若节点数不一致则返回 None。
        nodes_nn           : np.ndarray
            神经网络波函数检测到的节点位置。
        nodes_exact        : np.ndarray 或 None
            解析节点位置（若 exact_nodes 未实现则为 None）。
    """
    nodes_exact = physics_model.exact_nodes(n)
    nodes_nn    = find_numerical_nodes(psi_nn, x_np)

    n_nodes_nn    = len(nodes_nn)
    n_nodes_exact = len(nodes_exact) if nodes_exact is not None else None

    if nodes_exact is None:
        # 未实现解析节点，只返回数值节点数
        return False, n_nodes_nn, None, None, nodes_nn, None

    node_count_correct = (n_nodes_nn == n_nodes_exact)

    if node_count_correct and n_nodes_exact > 0:
        # 对节点排序后逐一比较
        nn_sorted    = np.sort(nodes_nn)
        exact_sorted = np.sort(nodes_exact)
        node_pos_error = np.max(np.abs(nn_sorted - exact_sorted))
    elif node_count_correct and n_nodes_exact == 0:
        # 节点数均为零，无位置误差
        node_pos_error = 0.0
    else:
        node_pos_error = None

    return node_count_correct, n_nodes_nn, n_nodes_exact, \
           node_pos_error, nodes_nn, nodes_exact

# ============================================================
# 训练单个态
# ============================================================
def train_one_state(physics_model, prev_states):
    model = WaveNet().to(device)
    x = physics_model.x

    def compute_loss():
        energy, psi = energy_functional(model, x, physics_model)
        norm = torch.trapz(psi**2, x, dim=0)
        psi_norm = psi / torch.sqrt(norm + 1e-8)
        ortho_loss = torch.tensor(0.0, device=device)
        for p in prev_states:
            overlap = torch.trapz(
                psi_norm.squeeze() * p.squeeze(), x.squeeze()
            )
            ortho_loss += overlap**2
        ortho_weight = CONFIG["ortho_weight"] if len(prev_states) > 0 else 0.0
        loss = energy.squeeze() + ortho_weight * ortho_loss.squeeze()
        return loss, energy.squeeze(), ortho_loss.squeeze()

    # ---------- Adam ----------
    adam_opt = optim.Adam(model.parameters(), lr=CONFIG["adam_lr"])
    for epoch in range(CONFIG["adam_epochs"]):
        adam_opt.zero_grad()
        loss, e, ortho = compute_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam_opt.step()
        if epoch % CONFIG["print_every_adam"] == 0:
            print(f"  [Adam]  Epoch {epoch:5d} | "
                  f"Loss={loss.item():.8f} | "
                  f"Energy={e.item():.8f} | "
                  f"Ortho={ortho.item():.3e}")

    # ---------- L-BFGS ----------
    lbfgs_opt = optim.LBFGS(
        model.parameters(),
        lr=CONFIG["lbfgs_lr"],
        max_iter=10,
        max_eval=15,
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
        history_size=50,
        line_search_fn="strong_wolfe"
    )
    for step in range(CONFIG["lbfgs_steps"]):
        def closure():
            lbfgs_opt.zero_grad()
            loss, _, _ = compute_loss()
            loss.backward()
            return loss
        lbfgs_opt.step(closure)
        if step % CONFIG["print_every_lbfgs"] == 0:
            loss_now, e_now, ortho_now = compute_loss()
            print(f"  [LBFGS] Step  {step:4d} | "
                  f"Loss={loss_now.item():.10f} | "
                  f"Energy={e_now.item():.10f} | "
                  f"Ortho={ortho_now.item():.3e}")

    # ---------- 最终正交化 + 归一化 ----------
    with torch.no_grad():
        psi_final = physics_model.apply_boundary(model, x)
        for p in prev_states:
            overlap = torch.trapz(
                psi_final.squeeze() * p.squeeze(), x.squeeze()
            )
            psi_final -= overlap * p
        norm_val = torch.sqrt(
            torch.trapz(psi_final.squeeze()**2, x.squeeze()) + 1e-12
        )
        psi_final = psi_final / norm_val

    e_final, _ = energy_functional(model, x, physics_model)
    return model, psi_final.detach(), e_final.item()

# ============================================================
# 统一训练 + 输出 + 绘图
# ============================================================
def train_and_plot(model_name, physics_model):
    print(f"{'='*60}")
    print(f"  开始训练: {model_name}")
    print(f"{'='*60}")

    physics_model.setup_grid()
    x     = physics_model.x
    x_np  = x.detach().cpu().numpy().flatten()

    all_psi = []
    all_E   = []
    num_states = CONFIG["num_states"]

    for n in range(num_states):
        print(f"{'─'*50}")
        print(f"  训练 n={n} 态...")
        print(f"{'─'*50}")

        _, psi_n, E_n = train_one_state(physics_model, all_psi)

        # ── 符号对齐 ──────────────────────────────────────────
        psi_ex    = physics_model.exact_wavefunction(x, n)
        psi_n_np  = psi_n.cpu().numpy().flatten()
        if np.trapz(psi_n_np * psi_ex, x_np) < 0:
            psi_n    = -psi_n
            psi_n_np = -psi_n_np

        all_psi.append(psi_n)
        all_E.append(E_n)

        # ── 能量信息 ──────────────────────────────────────────
        E_ex      = physics_model.exact_energy(n)
        E_abs_err = abs(E_n - E_ex)
        E_rel_err = E_abs_err / abs(E_ex)

        print(f"\n  ✅ 能量结果  n={n}")
        print(f"     E_NN     = {E_n:.10f}")
        print(f"     E_exact  = {E_ex:.10f}")
        print(f"     |ΔE|     = {E_abs_err:.3e}")
        print(f"     相对误差  = {E_rel_err:.3e}")

        # ── 波函数 L2 相对误差 ────────────────────────────────
        psi_rel_err = compute_wavefunction_relative_error(
            psi_n_np, psi_ex, x_np
        )
        print(f"\n  📐 波函数误差  n={n}")
        print(f"     ‖ψ_NN − ψ_exact‖ / ‖ψ_exact‖ = {psi_rel_err:.3e}")

        # ── 节点分析 ──────────────────────────────────────────
        (node_correct,
         n_nodes_nn,
         n_nodes_exact,
         node_pos_err,
         nodes_nn,
         nodes_exact) = compute_node_error(psi_n_np, x_np, physics_model, n)

        print(f"  🔵 节点分析  n={n}")

        if n_nodes_exact is not None:
            correctness_str = "✓ 正确" if node_correct else "✗ 错误"
            print(f"     解析节点数         = {n_nodes_exact}")
            print(f"     神经网络节点数      = {n_nodes_nn}  {correctness_str}")
        else:
            print(f"     神经网络节点数      = {n_nodes_nn}  (解析节点数未提供)")

        if nodes_exact is not None and len(nodes_exact) > 0:
            exact_str = ", ".join([f"{v:.6f}" for v in np.sort(nodes_exact)])
            print(f"     解析节点位置        = [{exact_str}]")

        if len(nodes_nn) > 0:
            nn_str = ", ".join([f"{v:.6f}" for v in np.sort(nodes_nn)])
            print(f"     神经网络节点位置    = [{nn_str}]")
        else:
            print(f"     神经网络节点位置    = (无节点)")

        if node_pos_err is not None:
            if n_nodes_exact == 0:
                print(f"     最大节点位置误差    = 0.000e+00  (无内部节点)")
            else:
                print(f"     最大节点位置误差    = {node_pos_err:.3e}")
        elif n_nodes_exact is not None and not node_correct:
            print(f"     最大节点位置误差    = N/A  (节点数不匹配，无法比较)")

    # ── 绘图 ──────────────────────────────────────────────────
    plt.figure(figsize=(12, 7))
    for n in range(num_states):
        psi_nn = all_psi[n].cpu().numpy().flatten()
        psi_ex = physics_model.exact_wavefunction(x, n)
        if np.trapz(psi_nn * psi_ex, x_np) < 0:
            psi_nn = -psi_nn
        plt.plot(x_np, psi_nn, lw=2,          label=f"NN n={n}")
        plt.plot(x_np, psi_ex, '--', lw=1.5,  label=f"Exact n={n}")

    plt.title(f"{model_name}: Neural Network vs Exact", fontsize=14)
    plt.xlabel("x")
    plt.ylabel("ψ(x)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{model_name}_compare.pdf", dpi=300)
    plt.show()

    # ── 汇总表格 ──────────────────────────────────────────────
    print(f"{'='*60}")
    print(f"  📊 {model_name} 汇总")
    print(f"{'='*60}")
    header = (f"  {'n':>3}  {'E_NN':>14}  {'E_exact':>14}  "
              f"{'|ΔE|':>10}  {'E_rel':>10}  "
              f"{'ψ_rel':>10}  {'节点正确':>8}  {'节点误差':>10}")
    print(header)
    print("  " + "─" * (len(header) - 2))

    for n in range(num_states):
        E_n   = all_E[n]
        E_ex  = physics_model.exact_energy(n)
        psi_nn_np = all_psi[n].cpu().numpy().flatten()
        psi_ex    = physics_model.exact_wavefunction(x, n)
        if np.trapz(psi_nn_np * psi_ex, x_np) < 0:
            psi_nn_np = -psi_nn_np

        E_abs = abs(E_n - E_ex)
        E_rel = E_abs / abs(E_ex)
        psi_rel = compute_wavefunction_relative_error(psi_nn_np, psi_ex, x_np)

        (node_correct, n_nodes_nn, n_nodes_exact,
         node_pos_err, _, _) = compute_node_error(
            psi_nn_np, x_np, physics_model, n
        )

        if n_nodes_exact is not None:
            node_ok_str = "✓" if node_correct else "✗"
        else:
            node_ok_str = "?"

        if node_pos_err is not None:
            node_err_str = f"{node_pos_err:.3e}"
        else:
            node_err_str = "N/A"

        print(f"  {n:>3}  {E_n:>14.8f}  {E_ex:>14.8f}  "
              f"{E_abs:>10.3e}  {E_rel:>10.3e}  "
              f"{psi_rel:>10.3e}  {node_ok_str:^8}  {node_err_str:>10}")

# ============================================================
# 全局设备与随机种子
# ============================================================
torch.manual_seed(0)
np.random.seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    model1 = InfiniteSquareWell()
    train_and_plot("infinite_square_well", model1)

    model2 = HarmonicOscillator()
    train_and_plot("simple_harmonic_oscillator", model2)
