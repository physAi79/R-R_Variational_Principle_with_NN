'''
21 版本，比20版本，多了波函数的相对误差，以及节点数是否正确，以及节点位置误差
22版，比21版，多了本征态的重叠矩阵
23版本，加入损失函数收敛曲线，adam+adam_l_bfgs
     对每个模型，分别画：
       图一：n=0 和 n=2 的 Total Loss 收敛曲线（同一张图）
       图二：n=0 和 n=2 的 Ortho Loss 收敛曲线（同一张图）
24版本，将收敛曲线图改为 2×2 子图，分别显示 n=0,1,2,3
     图一：Total Loss  2×2 子图
     图二：Ortho Loss  2×2 子图
26版本，加入了简谐振子的奇偶性先验
271版本，方势阱模型加入了边界损失函数。
本版修改：
     对无限深方势阱，不再使用 x(L-x) 边界因子。
     神经网络直接学习整个波函数 psi_NN(x)=NN(x)。
     但仍然通过损失函数加入边界条件：
         psi(0)=0, psi(L)=0
     即加入 boundary loss:
         L_bc = |psi(0)|^2 + |psi(L)|^2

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
# 全局配置文件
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

    # 新增：无限深方势阱边界条件惩罚权重
    # 用于约束 psi(0)=0, psi(L)=0
    "boundary_weight": 1000.0,

    "print_every_adam": 500,
    "print_every_lbfgs": 5,
    "num_states": 4
}


# ============================================================
# 模型基类
# ============================================================
class QuantumModel:
    def __init__(self):
        self.x  = None
        self.dx = None
        self.N  = None

    def setup_grid(self):
        raise NotImplementedError

    def potential(self, x):
        raise NotImplementedError

    def exact_energy(self, n):
        raise NotImplementedError

    def exact_wavefunction(self, x, n):
        raise NotImplementedError

    def apply_boundary(self, model, x, n=None):
        raise NotImplementedError

    def exact_nodes(self, n):
        return None


# ============================================================
# 简谐振子
# ============================================================
class HarmonicOscillator(QuantumModel):
    def __init__(self):
        super().__init__()
        self.k     = CONFIG["harmonic_k"]
        self.omega = np.sqrt(self.k / CONFIG["mass"])

    def setup_grid(self):
        self.N = CONFIG["harmonic_N_grid"]
        x_min, x_max = CONFIG["harmonic_x_range"]
        self.x = torch.linspace(
            x_min, x_max, self.N, device=device).view(-1, 1)
        self.x.requires_grad_(True)
        self.dx = (x_max - x_min) / (self.N - 1)
        return self.x, self.dx

    def potential(self, x):
        return 0.5 * self.k * x**2

    def exact_energy(self, n):
        return (n + 0.5) * CONFIG["hbar"] * self.omega

    def exact_wavefunction(self, x, n):
        x_np  = x.detach().cpu().numpy().flatten()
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

    def apply_boundary(self, model, x, n=None):
        """
        简谐振子奇偶性先验：

        n = 0, 2, ... 偶宇称：
            psi(x) = exp(-x^2/2) * NN(x^2)

        n = 1, 3, ... 奇宇称：
            psi(x) = exp(-x^2/2) * x * NN(x^2)
        """
        if n is None:
            return torch.exp(-0.5 * x**2) * model(x)

        z = x**2

        if n % 2 == 0:
            return torch.exp(-0.5 * x**2) * model(z)
        else:
            return torch.exp(-0.5 * x**2) * x * model(z)


# ============================================================
# 无限深方势阱
# ============================================================
class InfiniteSquareWell(QuantumModel):
    def __init__(self):
        super().__init__()
        self.L = CONFIG["square_well_L"]

    def setup_grid(self):
        self.N = CONFIG["square_well_N_grid"]
        self.x = torch.linspace(
            0, self.L, self.N, device=device).view(-1, 1)
        self.x.requires_grad_(True)
        self.dx = self.L / (self.N - 1)
        return self.x, self.dx

    def potential(self, x):
        return torch.zeros_like(x)

    def exact_energy(self, n):
        return (np.pi**2 * CONFIG["hbar"]**2 * (n + 1)**2) / \
               (2 * CONFIG["mass"] * self.L**2)

    def exact_wavefunction(self, x, n):
        x_np   = x.detach().cpu().numpy().flatten()
        n_phys = n + 1
        return np.sqrt(2 / self.L) * np.sin(n_phys * np.pi * x_np / self.L)

    def exact_nodes(self, n):
        n_phys = n + 1
        return np.array([k * self.L / n_phys for k in range(1, n_phys)])

    def apply_boundary(self, model, x, n=None):
        """
        本版修改：

        不再使用边界因子：
            x(L-x)/(L/2)^2

        神经网络直接输出整个波函数：
            psi_NN(x) = NN(x)

        边界条件：
            psi(0)=0, psi(L)=0

        不在这里硬性施加，而是在损失函数中通过 boundary loss 软约束。
        """
        return model(x)


# ============================================================
# 神经网络
# ============================================================
class WaveNet(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = CONFIG["net_hidden_dim"]
        depth      = CONFIG["net_depth"]

        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, 1))

        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


# ============================================================
# 能量泛函
# ============================================================
def energy_functional(model, x, physics_model, state_n=None):
    psi = physics_model.apply_boundary(model, x, state_n)

    dpsi_dx = torch.autograd.grad(
        outputs=psi,
        inputs=x,
        grad_outputs=torch.ones_like(psi),
        create_graph=True,
        retain_graph=True
    )[0]

    kinetic   = 0.5 * torch.trapz(dpsi_dx**2, x, dim=0)
    V         = physics_model.potential(x)
    potential = torch.trapz(V * psi**2, x, dim=0)
    norm      = torch.trapz(psi**2, x, dim=0)

    energy = (kinetic + potential) / norm

    return energy, psi


# ============================================================
# 辅助函数一：波函数 L2 相对误差
# ============================================================
def compute_wavefunction_relative_error(psi_nn, psi_ex, x_np):
    diff        = psi_nn - psi_ex
    numerator   = np.sqrt(np.trapz(diff**2, x_np))
    denominator = np.sqrt(np.trapz(psi_ex**2, x_np))
    return np.inf if denominator < 1e-14 else numerator / denominator


# ============================================================
# 辅助函数二：检测节点
# ============================================================
def find_numerical_nodes(psi_np, x_np):
    nodes = []
    for i in range(len(psi_np) - 1):
        if psi_np[i] * psi_np[i + 1] < 0:
            x_node = x_np[i] - psi_np[i] * (x_np[i + 1] - x_np[i]) / \
                     (psi_np[i + 1] - psi_np[i])
            nodes.append(x_node)
    return np.array(nodes)


# ============================================================
# 辅助函数三：节点数检查与位置误差
# ============================================================
def compute_node_error(psi_nn, x_np, physics_model, n):
    nodes_exact   = physics_model.exact_nodes(n)
    nodes_nn      = find_numerical_nodes(psi_nn, x_np)
    n_nodes_nn    = len(nodes_nn)
    n_nodes_exact = len(nodes_exact) if nodes_exact is not None else None

    if nodes_exact is None:
        return False, n_nodes_nn, None, None, nodes_nn, None

    node_count_correct = (n_nodes_nn == n_nodes_exact)

    if node_count_correct and n_nodes_exact > 0:
        node_pos_error = np.max(
            np.abs(np.sort(nodes_nn) - np.sort(nodes_exact)))
    elif node_count_correct and n_nodes_exact == 0:
        node_pos_error = 0.0
    else:
        node_pos_error = None

    return node_count_correct, n_nodes_nn, n_nodes_exact, \
           node_pos_error, nodes_nn, nodes_exact


# ============================================================
# 辅助函数四：计算重叠矩阵
# ============================================================
def compute_overlap_matrix(all_psi, x_np):
    num      = len(all_psi)
    S        = np.zeros((num, num))
    psi_list = [p.cpu().numpy().flatten() for p in all_psi]

    for m in range(num):
        for nn in range(num):
            S[m, nn] = np.trapz(psi_list[m] * psi_list[nn], x_np)

    return S


# ============================================================
# 辅助函数五：打印重叠矩阵
# ============================================================
def print_overlap_matrix(S, num_states):
    n = num_states

    print(f"  🔲 本征态重叠矩阵  S[m,n] = ∫ ψ_m ψ_n dx")
    print(f"     理想值：对角元 = 1，非对角元 = 0")
    print("        " + "".join([f"  n={j:>2}" for j in range(n)]))
    print("        " + "─" * (7 * n))

    for m in range(n):
        row = f"  m={m:>2}  |"
        for k in range(n):
            row += f"  {S[m, k]:+.4f}"
        print(row)

    print("        " + "─" * (7 * n))

    I = np.eye(n)

    print(f"     对角元与 1 的最大偏差        = "
          f"{np.max(np.abs(np.diag(S) - 1.0)):.3e}")
    print(f"     非对角元绝对值的最大值        = "
          f"{np.max(np.abs(S - np.diag(np.diag(S)))):.3e}")
    print(f"     总体正交归一化误差 max|S−I|   = "
          f"{np.max(np.abs(S - I)):.3e}")


# ============================================================
# 辅助函数六：绘制 Total Loss 收敛曲线，2×2 子图
# ============================================================
def plot_total_loss_curves(model_name, history_dict):
    COLOR = "steelblue"

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"{model_name}  —  Total Loss Curve", fontsize=14, y=1.01)

    pos = {
        0: (0, 0),
        1: (0, 1),
        2: (1, 0),
        3: (1, 1)
    }

    for state_n in range(4):
        row, col = pos[state_n]
        ax = axes[row][col]

        if state_n not in history_dict:
            ax.text(0.5, 0.5, "数据缺失",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"n={state_n}", fontsize=12)
            continue

        hist        = history_dict[state_n]
        n_adam      = hist["n_adam"]
        adam_total  = np.array(hist["adam_total"])
        lbfgs_total = np.array(hist["lbfgs_total"])

        x_adam  = np.arange(len(adam_total))
        x_lbfgs = np.arange(n_adam, n_adam + len(lbfgs_total))

        ax.plot(x_adam, adam_total,
                color=COLOR, lw=1.5, linestyle="-",
                label="Adam")

        if len(lbfgs_total) > 0:
            ax.plot(x_lbfgs, lbfgs_total,
                    color=COLOR, lw=1.5, linestyle="--",
                    label="L-BFGS")

        ax.axvline(x=n_adam, color="gray", lw=1.0,
                   linestyle=":", label=f"L-BFGS Start")

        ax.text(n_adam,
                ax.get_ylim()[1] if ax.get_ylim()[1] != 1.0 else 1,
                f" L-BFGS Start",
                color="gray", fontsize=8, va="top")

        E_ex = hist["exact_energy"]

        ax.axhline(y=E_ex, color="crimson", lw=1.0,
                   linestyle="-.",
                   label=f"E_exact={E_ex:.5f}")

        ax.set_title(f"n={state_n}  (E_exact={E_ex:.5f})", fontsize=11)
        ax.set_xlabel("epochs", fontsize=9)
        ax.set_ylabel("Total Loss", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fname = f"{model_name}_total_loss.pdf"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"  📈 Total Loss 曲线已保存: {fname}")


# ============================================================
# 辅助函数七：绘制 Ortho Loss 收敛曲线，2×2 子图
# ============================================================
def plot_ortho_loss_curves(model_name, history_dict):
    COLOR = "darkorange"

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"{model_name}  —  Ortho Loss Curve",
                 fontsize=14, y=1.01)

    pos = {
        0: (0, 0),
        1: (0, 1),
        2: (1, 0),
        3: (1, 1)
    }

    for state_n in range(4):
        row, col = pos[state_n]
        ax = axes[row][col]

        if state_n not in history_dict:
            ax.text(0.5, 0.5, "数据缺失",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"n={state_n}", fontsize=12)
            continue

        hist        = history_dict[state_n]
        n_adam      = hist["n_adam"]
        adam_ortho  = np.array(hist["adam_ortho"])
        lbfgs_ortho = np.array(hist["lbfgs_ortho"])

        x_adam  = np.arange(len(adam_ortho))
        x_lbfgs = np.arange(n_adam, n_adam + len(lbfgs_ortho))

        ax.plot(x_adam, adam_ortho,
                color=COLOR, lw=1.5, linestyle="-",
                label="Adam")

        if len(lbfgs_ortho) > 0:
            ax.plot(x_lbfgs, lbfgs_ortho,
                    color=COLOR, lw=1.5, linestyle="--",
                    label="L-BFGS")

        ax.axvline(x=n_adam, color="gray", lw=1.0,
                   linestyle=":", label=f"L-BFGS 起始")

        ax.text(n_adam, 1, f" L-BFGS 起始",
                color="gray", fontsize=8,
                va="top", transform=ax.get_xaxis_transform())

        if state_n == 0:
            ax.text(0.5, 0.5,
                    "n=0 Orthogonal penalty with no preceding state ≡ 0",
                    ha="center", va="center",
                    transform=ax.transAxes,
                    fontsize=10, color="gray",
                    bbox=dict(boxstyle="round", fc="white", alpha=0.7))

        ax.set_title(f"n={state_n}", fontsize=11)
        ax.set_xlabel("epochs", fontsize=9)
        ax.set_ylabel(
            "Ortho Loss " +
            r'$\mathbf{\lambda	imes\sum\left<\psi_i|\psi_n\right>^2}$',
            fontsize=9
        )

        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fname = f"{model_name}_ortho_loss.pdf"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"  📈 Ortho Loss 曲线已保存: {fname}")


# ============================================================
# 训练单个态
# ============================================================
def train_one_state(physics_model, prev_states, state_n):
    """
    返回
    ----
    model     : WaveNet
    psi_final : torch.Tensor
    e_final   : float
    history   : dict
    """
    model = WaveNet().to(device)
    x     = physics_model.x

    adam_total_hist  = []
    adam_ortho_hist  = []
    lbfgs_total_hist = []
    lbfgs_ortho_hist = []

    def compute_loss():
        energy, psi = energy_functional(model, x, physics_model, state_n)

        norm     = torch.trapz(psi**2, x, dim=0)
        psi_norm = psi / torch.sqrt(norm + 1e-8)

        # ========================================================
        # 正交损失
        # ========================================================
        ortho_loss = torch.tensor(0.0, device=device)

        for p in prev_states:
            overlap = torch.trapz(
                psi_norm.squeeze() * p.squeeze(),
                x.squeeze()
            )
            ortho_loss += overlap**2

        ortho_weight = CONFIG["ortho_weight"] if len(prev_states) > 0 else 0.0

        # ========================================================
        # 边界条件损失
        #
        # 只对无限深方势阱启用：
        #
        #   psi(0)=0
        #   psi(L)=0
        #
        # 这里使用归一化后的 psi_norm 来计算边界损失，
        # 防止网络通过整体缩小波函数幅值来逃避边界惩罚。
        # ========================================================
        boundary_loss = torch.tensor(0.0, device=device)

        if isinstance(physics_model, InfiniteSquareWell):
            psi_left  = psi_norm[0]
            psi_right = psi_norm[-1]

            boundary_loss = psi_left.pow(2) + psi_right.pow(2)

        boundary_weight = CONFIG["boundary_weight"]

        # ========================================================
        # 总损失
        # ========================================================
        loss = (
            energy.squeeze()
            + ortho_weight * ortho_loss.squeeze()
            + boundary_weight * boundary_loss.squeeze()
        )

        return loss, energy.squeeze(), ortho_loss.squeeze(), boundary_loss.squeeze()

    # ============================================================
    # Adam 阶段
    # ============================================================
    adam_opt = optim.Adam(model.parameters(), lr=CONFIG["adam_lr"])

    for epoch in range(CONFIG["adam_epochs"]):
        adam_opt.zero_grad()

        loss, e, ortho, boundary = compute_loss()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        adam_opt.step()

        adam_total_hist.append(loss.item())
        adam_ortho_hist.append(ortho.item())

        if epoch % CONFIG["print_every_adam"] == 0:
            print(f"  [Adam]  Epoch {epoch:5d} | "
                  f"Loss={loss.item():.8f} | "
                  f"Energy={e.item():.8f} | "
                  f"Ortho={ortho.item():.3e} | "
                  f"Boundary={boundary.item():.3e}")

    n_adam = len(adam_total_hist)

    # ============================================================
    # L-BFGS 阶段
    # ============================================================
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

            loss, _, ortho, boundary = compute_loss()

            loss.backward()

            lbfgs_total_hist.append(loss.item())
            lbfgs_ortho_hist.append(ortho.item())

            return loss

        lbfgs_opt.step(closure)

        if step % CONFIG["print_every_lbfgs"] == 0:
            loss_now, e_now, ortho_now, boundary_now = compute_loss()

            print(f"  [LBFGS] Step  {step:4d} | "
                  f"Loss={loss_now.item():.10f} | "
                  f"Energy={e_now.item():.10f} | "
                  f"Ortho={ortho_now.item():.3e} | "
                  f"Boundary={boundary_now.item():.3e}")

    # ============================================================
    # 最终正交化 + 归一化
    # ============================================================
    with torch.no_grad():
        psi_final = physics_model.apply_boundary(model, x, state_n)

        for p in prev_states:
            overlap = torch.trapz(
                psi_final.squeeze() * p.squeeze(),
                x.squeeze()
            )
            psi_final -= overlap * p

        norm_val = torch.sqrt(
            torch.trapz(psi_final.squeeze()**2, x.squeeze()) + 1e-12
        )

        psi_final = psi_final / norm_val

    e_final, _ = energy_functional(model, x, physics_model, state_n)

    history = {
        "adam_total":  adam_total_hist,
        "adam_ortho":  adam_ortho_hist,
        "lbfgs_total": lbfgs_total_hist,
        "lbfgs_ortho": lbfgs_ortho_hist,
        "n_adam":      n_adam,
    }

    return model, psi_final.detach(), e_final.item(), history


# ============================================================
# 统一训练 + 输出 + 绘图
# ============================================================
def train_and_plot(model_name, physics_model):
    print(f"{'=' * 60}")
    print(f"  开始训练: {model_name}")
    print(f"{'=' * 60}")

    physics_model.setup_grid()

    x          = physics_model.x
    x_np       = x.detach().cpu().numpy().flatten()
    num_states = CONFIG["num_states"]

    all_psi = []
    all_E   = []

    loss_history_for_plot = {}

    # ============================================================
    # 逐态训练
    # ============================================================
    for n in range(num_states):
        print(f"{'─' * 50}")
        print(f"  训练 n={n} 态...")
        print(f"{'─' * 50}")

        _, psi_n, E_n, history = train_one_state(physics_model, all_psi, n)

        # ========================================================
        # 符号对齐
        # ========================================================
        psi_ex   = physics_model.exact_wavefunction(x, n)
        psi_n_np = psi_n.cpu().numpy().flatten()

        if np.trapz(psi_n_np * psi_ex, x_np) < 0:
            psi_n    = -psi_n
            psi_n_np = -psi_n_np

        all_psi.append(psi_n)
        all_E.append(E_n)

        loss_history_for_plot[n] = {
            "adam_total":   history["adam_total"],
            "adam_ortho":   history["adam_ortho"],
            "lbfgs_total":  history["lbfgs_total"],
            "lbfgs_ortho":  history["lbfgs_ortho"],
            "n_adam":       history["n_adam"],
            "exact_energy": physics_model.exact_energy(n),
        }

        # ========================================================
        # 能量信息
        # ========================================================
        E_ex      = physics_model.exact_energy(n)
        E_abs_err = abs(E_n - E_ex)
        E_rel_err = E_abs_err / abs(E_ex)

        print(f"  ✅ 能量结果  n={n}")
        print(f"     E_NN     = {E_n:.10f}")
        print(f"     E_exact  = {E_ex:.10f}")
        print(f"     |ΔE|     = {E_abs_err:.3e}")
        print(f"     相对误差  = {E_rel_err:.3e}")

        # ========================================================
        # 如果是无限深方势阱，额外打印边界值
        # ========================================================
        if isinstance(physics_model, InfiniteSquareWell):
            print(f"  🚧 边界条件检查  n={n}")
            print(f"     psi_NN(0) = {psi_n_np[0]:+.6e}")
            print(f"     psi_NN(L) = {psi_n_np[-1]:+.6e}")

        # ========================================================
        # 波函数 L2 相对误差
        # ========================================================
        psi_rel_err = compute_wavefunction_relative_error(
            psi_n_np, psi_ex, x_np)

        print(f"  📐 波函数误差  n={n}")
        print(f"     ‖ψ_NN − ψ_exact‖ / ‖ψ_exact‖ = {psi_rel_err:.3e}")

        # ========================================================
        # 节点分析
        # ========================================================
        (node_correct, n_nodes_nn, n_nodes_exact,
         node_pos_err, nodes_nn, nodes_exact) = \
            compute_node_error(psi_n_np, x_np, physics_model, n)

        print(f"  🔵 节点分析  n={n}")

        if n_nodes_exact is not None:
            correctness_str = "✓ 正确" if node_correct else "✗ 错误"
            print(f"     解析节点数         = {n_nodes_exact}")
            print(f"     神经网络节点数      = {n_nodes_nn}  {correctness_str}")
        else:
            print(f"     神经网络节点数      = {n_nodes_nn}  (解析节点数未提供)")

        if nodes_exact is not None and len(nodes_exact) > 0:
            exact_str = ", ".join(
                [f"{v:.6f}" for v in np.sort(nodes_exact)])
            print(f"     解析节点位置        = [{exact_str}]")

        if len(nodes_nn) > 0:
            nn_str = ", ".join(
                [f"{v:.6f}" for v in np.sort(nodes_nn)])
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

    # ============================================================
    # 波函数对比图
    # ============================================================
    plt.figure(figsize=(12, 7))

    for n in range(num_states):
        psi_nn = all_psi[n].cpu().numpy().flatten()
        psi_ex = physics_model.exact_wavefunction(x, n)

        if np.trapz(psi_nn * psi_ex, x_np) < 0:
            psi_nn = -psi_nn

        plt.plot(x_np, psi_nn, lw=2, label=f"NN n={n}")
        plt.plot(x_np, psi_ex, '--', lw=1.5, label=f"Exact n={n}")

    plt.title(f"{model_name}: Neural Network vs Exact", fontsize=14)
    plt.xlabel("x")
    plt.ylabel(r'$\psi(x)$')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{model_name}_compare.pdf", dpi=300)
    plt.show()

    # ============================================================
    # 汇总表格
    # ============================================================
    print(f"{'=' * 60}")
    print(f"  📊 {model_name} 汇总")
    print(f"{'=' * 60}")

    header = (f"  {'n':>3}  {'E_NN':>14}  {'E_exact':>14}  "
              f"{'|ΔE|':>10}  {'E_rel':>10}  "
              f"{'ψ_rel':>10}  {'节点正确':>8}  {'节点误差':>10}")

    print(header)
    print("  " + "─" * (len(header) - 2))

    for n in range(num_states):
        E_n       = all_E[n]
        E_ex      = physics_model.exact_energy(n)
        psi_nn_np = all_psi[n].cpu().numpy().flatten()
        psi_ex    = physics_model.exact_wavefunction(x, n)

        if np.trapz(psi_nn_np * psi_ex, x_np) < 0:
            psi_nn_np = -psi_nn_np

        E_abs   = abs(E_n - E_ex)
        E_rel   = E_abs / abs(E_ex)
        psi_rel = compute_wavefunction_relative_error(
            psi_nn_np, psi_ex, x_np)

        (node_correct, _, n_nodes_exact,
         node_pos_err, _, _) = compute_node_error(
            psi_nn_np, x_np, physics_model, n)

        node_ok_str = ("✓" if node_correct else "✗") \
                      if n_nodes_exact is not None else "?"

        node_err_str = f"{node_pos_err:.3e}" \
                       if node_pos_err is not None else "N/A"

        print(f"  {n:>3}  {E_n:>14.8f}  {E_ex:>14.8f}  "
              f"{E_abs:>10.3e}  {E_rel:>10.3e}  "
              f"{psi_rel:>10.3e}  {node_ok_str:^8}  {node_err_str:>10}")

    # ============================================================
    # 重叠矩阵
    # ============================================================
    print(f"{'=' * 60}")
    print(f"  📊 {model_name} 本征态重叠矩阵")
    print(f"{'=' * 60}")

    aligned_psi = []

    for n in range(num_states):
        psi_nn_np = all_psi[n].cpu().numpy().flatten()
        psi_ex    = physics_model.exact_wavefunction(x, n)

        aligned_psi.append(
            -all_psi[n] if np.trapz(psi_nn_np * psi_ex, x_np) < 0
            else all_psi[n]
        )

    S = compute_overlap_matrix(aligned_psi, x_np)
    print_overlap_matrix(S, num_states)

    # ============================================================
    # 损失收敛曲线 2×2 子图
    # ============================================================
    print(f"{'=' * 60}")
    print(f"  📈 {model_name} 损失收敛曲线（2×2，n=0,1,2,3）")
    print(f"{'=' * 60}")

    plot_total_loss_curves(model_name, loss_history_for_plot)
    plot_ortho_loss_curves(model_name, loss_history_for_plot)


# ============================================================
# 全局设备与随机种子
# ============================================================
torch.manual_seed(0)
np.random.seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"当前使用设备: {device}")


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    model1 = InfiniteSquareWell()
    train_and_plot("infinite_square_well", model1)

    model2 = HarmonicOscillator()
    train_and_plot("simple_harmonic_oscillator", model2)
