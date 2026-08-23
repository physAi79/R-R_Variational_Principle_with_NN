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
26版本，加入了简谐振子的奇偶性先验， 也是ok版，也是final版本，最优的版本。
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
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 14,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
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
        self.x  = None
        self.dx = None
        self.N  = None

    def setup_grid(self):               raise NotImplementedError
    def potential(self, x):             raise NotImplementedError
    def exact_energy(self, n):          raise NotImplementedError
    def exact_wavefunction(self, x, n): raise NotImplementedError
    def apply_boundary(self, model, x, n=None): raise NotImplementedError
    def exact_nodes(self, n):           return None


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
        if   n == 0: psi = gauss
        elif n == 1: psi = x_np * gauss
        elif n == 2: psi = (2 * x_np**2 - 1.0) * gauss
        elif n == 3: psi = (2 * x_np**3 - 3.0 * x_np) * gauss
        else: raise NotImplementedError("只支持 n=0,1,2,3")
        norm = np.sqrt(np.trapz(psi**2, x_np))
        return psi / norm

    def exact_nodes(self, n):
        if   n == 0: return np.array([])
        elif n == 1: return np.array([0.0])
        elif n == 2: return np.array([-1.0/np.sqrt(2.0), 1.0/np.sqrt(2.0)])
        elif n == 3: return np.array([-np.sqrt(1.5), 0.0, np.sqrt(1.5)])
        else:        return None

    def apply_boundary(self, model, x, n=None):
        """
        简谐振子奇偶性先验：
        n = 0, 2, ... 偶宇称：
            psi(x) = exp(-x^2/2) * NN(x^2)

        n = 1, 3, ... 奇宇称：
            psi(x) = exp(-x^2/2) * x * NN(x^2)
        """
        if n is None:
            # 为了兼容旧调用，默认不加奇偶限制
            return torch.exp(-0.5 * x**2) * model(x)

        z = x**2

        if n % 2 == 0:
            # 偶态
            return torch.exp(-0.5 * x**2) * model(z)
        else:
            # 奇态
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
        return (np.pi**2 * CONFIG["hbar"]**2 * (n+1)**2) / \
               (2 * CONFIG["mass"] * self.L**2)

    def exact_wavefunction(self, x, n):
        x_np   = x.detach().cpu().numpy().flatten()
        n_phys = n + 1
        return np.sqrt(2/self.L) * np.sin(n_phys * np.pi * x_np / self.L)

    def exact_nodes(self, n):
        n_phys = n + 1
        return np.array([k * self.L / n_phys for k in range(1, n_phys)])

    def apply_boundary(self, model, x, n=None):
        boundary = x * (self.L - x) / (self.L / 2)**2
        return boundary * model(x)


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
    psi     = physics_model.apply_boundary(model, x, state_n)
    dpsi_dx = torch.autograd.grad(
        outputs=psi, inputs=x,
        grad_outputs=torch.ones_like(psi),
        create_graph=True, retain_graph=True
    )[0]
    kinetic   = 0.5 * torch.trapz(dpsi_dx**2, x, dim=0)
    V         = physics_model.potential(x)
    potential = torch.trapz(V * psi**2, x, dim=0)
    norm      = torch.trapz(psi**2,     x, dim=0)
    energy    = (kinetic + potential) / norm
    return energy, psi


# ============================================================
# 辅助函数一：波函数 L2 相对误差
# ============================================================
def compute_wavefunction_relative_error(psi_nn, psi_ex, x_np):
    diff        = psi_nn - psi_ex
    numerator   = np.sqrt(np.trapz(diff**2,   x_np))
    denominator = np.sqrt(np.trapz(psi_ex**2, x_np))
    return np.inf if denominator < 1e-14 else numerator / denominator

# ============================================================
# 辅助函数二：检测节点
# ============================================================
def find_numerical_nodes(psi_np, x_np):
    nodes = []
    for i in range(len(psi_np) - 1):
        if psi_np[i] * psi_np[i+1] < 0:
            x_node = x_np[i] - psi_np[i] * (x_np[i+1] - x_np[i]) / \
                     (psi_np[i+1] - psi_np[i])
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
            row += f"  {S[m,k]:+.4f}"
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
# 辅助函数六：绘制 Total Loss 收敛曲线（2×2 子图）← 24版修改
#
# 将 n=0,1,2,3 分别画在四个子图中。
# 每个子图：Adam 段实线，L-BFGS 段虚线，同色；
#           竖向点线标注 L-BFGS 起始位置；
#           水平点划线标注解析能量。
# 输出文件：{model_name}_total_loss.pdf
# ============================================================
def plot_total_loss_curves(model_name, history_dict):
    """
    参数
    ----
    model_name   : str
    history_dict : dict
        键为 n（int 0~3），值包含：
          "adam_total"  : list[float]
          "lbfgs_total" : list[float]
          "n_adam"      : int
          "exact_energy": float
    """
    COLOR = "steelblue"          # 每个子图统一使用单色，靠线型区分阶段

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"{model_name}  —  Total Loss Curve",     fontsize=14, y=1.01)

    # 子图位置映射：n -> (row, col)
    pos = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1)}

    for state_n in range(4):
        row, col = pos[state_n]
        ax = axes[row][col]

        if state_n not in history_dict:
            # 若该态数据缺失，仅标注说明
            ax.text(0.5, 0.5, "数据缺失",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"n={state_n}", fontsize=15)
            continue

        hist        = history_dict[state_n]
        n_adam      = hist["n_adam"]
        adam_total  = np.array(hist["adam_total"])
        lbfgs_total = np.array(hist["lbfgs_total"])

        x_adam  = np.arange(len(adam_total))
        x_lbfgs = np.arange(n_adam, n_adam + len(lbfgs_total))

        # ── Adam 段：实线 ──────────────────────────────────────
        ax.plot(x_adam, adam_total,
                color=COLOR, lw=1.5, linestyle="-",
                label="Adam")

        # ── L-BFGS 段：虚线 ───────────────────────────────────
        if len(lbfgs_total) > 0:
            ax.plot(x_lbfgs, lbfgs_total,
                    color=COLOR, lw=1.5, linestyle="--",
                    label="L-BFGS")

        # ── L-BFGS 起始竖线 + 文字标注 ────────────────────────
        ax.axvline(x=n_adam, color="gray", lw=1.0,
                   linestyle=":", label=f"L-BFGS Start (step {n_adam})")
        ax.text(n_adam, ax.get_ylim()[1] if ax.get_ylim()[1] != 1.0 else 1,
                f" L-BFGS Start",
                color="gray", fontsize=12, va="top") 

        # ── 解析能量参考线 ─────────────────────────────────────
        E_ex = hist["exact_energy"]
        ax.axhline(y=E_ex, color="crimson", lw=1.0,
                   linestyle="-.",
                   label=f"E_exact={E_ex:.5f}")

        ax.set_title(f"n={state_n}  (E_exact={E_ex:.5f})", fontsize=15)
        ax.set_xlabel("epochs", fontsize=14)
        ax.set_ylabel("Total Loss", fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    model_name_1 = model_name.replace(" ", "_")
    fname = f"{model_name_1}_total_loss.pdf"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"  📈 Total Loss 曲线已保存: {fname}")


# ============================================================
# 辅助函数七：绘制 Ortho Loss 收敛曲线（2×2 子图）← 24版修改
#
# 结构与函数六完全相同，纵轴改为正交惩罚项。
# 输出文件：{model_name}_ortho_loss.pdf
# ============================================================
def plot_ortho_loss_curves(model_name, history_dict):
    """
    参数同 plot_total_loss_curves，
    使用 "adam_ortho" / "lbfgs_ortho" 字段。
    """
    COLOR = "darkorange"

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"{model_name}  —  Ortho Loss Curve",
                 fontsize=14, y=1.01)

    pos = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1)}

    for state_n in range(4):
        row, col = pos[state_n]
        ax = axes[row][col]

        if state_n not in history_dict:
            ax.text(0.5, 0.5, "数据缺失",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"n={state_n}", fontsize=15)
            continue

        hist       = history_dict[state_n]
        n_adam     = hist["n_adam"]
        adam_ortho  = np.array(hist["adam_ortho"])
        lbfgs_ortho = np.array(hist["lbfgs_ortho"])

        x_adam  = np.arange(len(adam_ortho))
        x_lbfgs = np.arange(n_adam, n_adam + len(lbfgs_ortho))

        # ── Adam 段：实线 ──────────────────────────────────────
        ax.plot(x_adam, adam_ortho,
                color=COLOR, lw=1.5, linestyle="-",
                label="Adam")

        # ── L-BFGS 段：虚线 ───────────────────────────────────
        if len(lbfgs_ortho) > 0:
            ax.plot(x_lbfgs, lbfgs_ortho,
                    color=COLOR, lw=1.5, linestyle="--",
                    label="L-BFGS")

        # ── L-BFGS 起始竖线 + 文字标注 ────────────────────────
        ax.axvline(x=n_adam, color="gray", lw=1.0,
                   linestyle=":", label=f"L-BFGS Start (step {n_adam})")
        ax.text(n_adam, 1, f" L-BFGS ",
                color="gray", fontsize=12,
                va="top", transform=ax.get_xaxis_transform())

        # n=0 时正交惩罚恒为 0，加文字说明
        if state_n == 0:
            ax.text(0.5, 0.5,
                    "n=0 Orthogonal penalty with no preceding state ≡ 0",
                    ha="center", va="center",
                    transform=ax.transAxes,
                    fontsize=12, color="gray",
                    bbox=dict(boxstyle="round", fc="white", alpha=0.7))

        ax.set_title(f"n={state_n}", fontsize=15)
        ax.set_xlabel("epochs", fontsize=14)
        ax.set_ylabel("Ortho Loss "+ r'$\mathbf{\lambda\times\sum\left<\psi_i|\psi_n\right>^2}$', fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    model_name_1 = model_name.replace(" ", "_")
    fname = f"{model_name_1}_ortho_loss.pdf"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"  📈 Ortho Loss 曲线已保存: {fname}")

# ==========================================================
# 画节点误差图
# ============================================================
# 辅助函数八：绘制简谐振子 n=2 态节点位置误差示意图
#
# 显示内容：
#   1. n=2 的神经网络波函数
#   2. n=2 的解析波函数
#   3. 解析节点位置
#   4. 神经网络预测节点位置
#   5. 节点位置误差 Δx 的双向箭头标注
#
# 输出文件：
#   simple_harmonic_oscillator_n2_node_error.pdf
# ============================================================
def plot_harmonic_n2_node_error(physics_model, psi_n_tensor, model_name):
    """
    专门绘制简谐振子 n=2 态节点位置误差示意图。

    参数
    ----
    physics_model : HarmonicOscillator
        已经 setup_grid() 的简谐振子模型

    psi_n_tensor : torch.Tensor
        已训练并归一化后的 n=2 态神经网络波函数

    model_name : str
        模型名称，用于保存文件名
    """

    n = 2

    x = physics_model.x
    x_np = x.detach().cpu().numpy().flatten()

    psi_nn = psi_n_tensor.detach().cpu().numpy().flatten()
    psi_ex = physics_model.exact_wavefunction(x, n)

    # Deliberately distorted even-parity trial wave function:
    # psi_alpha = sqrt(1-alpha^2) psi_2 + alpha psi_4, alpha = 0.2.
    # In the natural units used here (hbar = omega = k = 1),
    # psi_4 is proportional to H_4(x) exp(-x^2/2), where
    # H_4(x) = 16 x^4 - 48 x^2 + 12.
    alpha = 0.2
    gauss = np.exp(-0.5 * x_np**2)
    psi_4 = (16.0 * x_np**4 - 48.0 * x_np**2 + 12.0) * gauss
    psi_4 /= np.sqrt(np.trapz(psi_4**2, x_np))
    psi_alpha = np.sqrt(1.0 - alpha**2) * psi_ex + alpha * psi_4
    psi_alpha /= np.sqrt(np.trapz(psi_alpha**2, x_np))

    # 符号对齐，避免整体相差一个负号
    if np.trapz(psi_nn * psi_ex, x_np) < 0:
        psi_nn = -psi_nn

    # 解析节点、构造态节点与神经网络节点
    nodes_exact = physics_model.exact_nodes(n)
    nodes_alpha = find_numerical_nodes(psi_alpha, x_np)
    nodes_nn = find_numerical_nodes(psi_nn, x_np)

    # 节点排序
    nodes_exact_sorted = np.sort(nodes_exact)
    nodes_alpha_sorted = np.sort(nodes_alpha)
    nodes_nn_sorted = np.sort(nodes_nn)

    # 只聚焦节点附近区域
    x_left, x_right = -2.8, 2.8
    mask = (x_np >= x_left) & (x_np <= x_right)

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(10, 6))

    # 波函数曲线
    ax.plot(
        x_np[mask], psi_ex[mask],
        color="black", linestyle="-", lw=2,
        label=r"Exact $\psi_2(x)$"
    )
    ax.plot(
        x_np[mask], psi_alpha[mask],
        color="red", linestyle="--", lw=2.2,
        label=(r"Distorted $\psi_{0.2}(x)$")
               # r"$\sqrt{1-\alpha^2}\,\psi_2+\alpha\psi_4$, "
               # r"$\alpha=0.2$")
    )
    # step0 = 4;
    ax.plot(
    x_np[mask], psi_nn[mask],
    color="steelblue", 
    linestyle="-", marker="o", 
    markevery=5,  # ✅ 关键：每5个点画一个圆圈
    lw=1.7,
    label=r"NN $\psi_2(x)$"
)

    # y=0 参考线
    ax.axhline(0.0, color="gray", lw=1.0, linestyle="-", alpha=0.7)

    # 解析节点
    for i, xe in enumerate(nodes_exact_sorted):
        ax.axvline(
            xe, color="black", linestyle=":", lw=1.5,
            label=r"Exact $\psi_2$ nodes" if i == 0 else None
        )
        ax.scatter(
            xe, 0.0, color="black", s=60, marker="o", zorder=5
        )

    # Nodes of the deliberately distorted trial wave function
    for i, xa in enumerate(nodes_alpha_sorted):
        ax.axvline(
            xa, color="red", linestyle="--", lw=1.5,
            label=r"Distorted $\psi_{0.2}$ nodes" if i == 0 else None
        )
        ax.scatter(
            xa, 0.0, color="red", s=70, marker="x", zorder=6
        )

    # 标注精确波函数与形变试探波函数之间的节点偏移
    if len(nodes_exact_sorted) == len(nodes_alpha_sorted):
        y_min, y_max = ax.get_ylim()
        y_span = y_max - y_min

        # Place both node-error arrows and labels at the same height.
        y_arrow = y_min + 0.15 * y_span

        for i, (xe, xa) in enumerate(zip(nodes_exact_sorted, nodes_alpha_sorted)):
            dx_err = abs(xa - xe)

            # 左右两个节点的箭头高度稍微错开

            ax.annotate(
                "",
                xy=(xa, y_arrow),
                xytext=(xe, y_arrow),
                arrowprops=dict(
                    arrowstyle="<->",
                    color="purple",
                    lw=1.8
                )
            )

            ax.text(
                0.5 * (xe + xa),
                y_arrow + 0.03 * y_span,
                rf"$|\Delta x_{i+1}|={dx_err:.2e}$",
                color="purple",
                fontsize=12,
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round", fc="white", alpha=0.8)
            )

        ax.text(
            0.03, 0.93,
            r"$\epsilon_{\psi}=0.201$" "\n" r"$\epsilon_E=3.2\%$",
            transform=ax.transAxes,
            fontsize=12,
            va="top",
            bbox=dict(boxstyle="round", fc="white", alpha=0.85)
        )

    else:
        ax.text(
            0.03, 0.93,
            "Node count mismatch:\n"
            f"Exact nodes = {len(nodes_exact_sorted)}, "
            f"Distorted nodes = {len(nodes_alpha_sorted)}",
            transform=ax.transAxes,
            fontsize=12,
            va="top",
            color="red",
            bbox=dict(boxstyle="round", fc="white", alpha=0.85)
        )

    # 在图上写出节点坐标
    exact_str = ", ".join([f"{v:.6f}" for v in nodes_exact_sorted])
    alpha_str = ", ".join([f"{v:.6f}" for v in nodes_alpha_sorted])

    ax.text(
        0.03, 0.03,
        f"Exact $\\psi_2$ nodes: [{exact_str}]\n"
        f"Distorted $\\psi_{{0.2}}$ nodes: [{alpha_str}]",
        transform=ax.transAxes,
        fontsize=12,
        va="bottom",
        bbox=dict(boxstyle="round", fc="white", alpha=0.85)
    )

    ax.set_title(
        r"Harmonic Oscillator: Distorted Trial Wave Function for $n=2$",
        fontsize=15
    )
    ax.set_xlabel("x", fontsize=14)
    ax.set_ylabel(r"$\psi_2(x)$", fontsize=14)
    ax.set_xlim(x_left, x_right)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=12, loc='lower right')
    fig.tight_layout()
    
    model_name_1 = model_name.replace(" ", "_")
    fname = f"{model_name_1}_n2_node_error.pdf"
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"  📍 简谐振子 n=2 节点位置误差示意图已保存: {fname}")

# ==========================================================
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
        energy, psi  = energy_functional(model, x, physics_model, state_n)
        norm         = torch.trapz(psi**2, x, dim=0)
        psi_norm     = psi / torch.sqrt(norm + 1e-8)

        ortho_loss   = torch.tensor(0.0, device=device)
        for p in prev_states:
            overlap    = torch.trapz(
                psi_norm.squeeze() * p.squeeze(), x.squeeze())
            ortho_loss += overlap**2

        ortho_weight = CONFIG["ortho_weight"] if len(prev_states) > 0 else 0.0
        loss = energy.squeeze() + ortho_weight * ortho_loss.squeeze()
        return loss, energy.squeeze(), ortho_loss.squeeze()


    # ── Adam ───────────────────────────────────────────────────
    adam_opt = optim.Adam(model.parameters(), lr=CONFIG["adam_lr"])
    for epoch in range(CONFIG["adam_epochs"]):
        adam_opt.zero_grad()
        loss, e, ortho = compute_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam_opt.step()

        adam_total_hist.append(loss.item())
        adam_ortho_hist.append(ortho.item())

        if epoch % CONFIG["print_every_adam"] == 0:
            print(f"  [Adam]  Epoch {epoch:5d} | "
                  f"Loss={loss.item():.8f} | "
                  f"Energy={e.item():.8f} | "
                  f"Ortho={ortho.item():.3e}")

    n_adam = len(adam_total_hist)

    # ── L-BFGS ─────────────────────────────────────────────────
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
            loss, _, ortho = compute_loss()
            loss.backward()
            lbfgs_total_hist.append(loss.item())
            lbfgs_ortho_hist.append(ortho.item())
            return loss
        lbfgs_opt.step(closure)

        if step % CONFIG["print_every_lbfgs"] == 0:
            loss_now, e_now, ortho_now = compute_loss()
            print(f"  [LBFGS] Step  {step:4d} | "
                  f"Loss={loss_now.item():.10f} | "
                  f"Energy={e_now.item():.10f} | "
                  f"Ortho={ortho_now.item():.3e}")

    # ── 最终正交化 + 归一化 ────────────────────────────────────
        # ── 最终正交化 + 归一化 ────────────────────────────────────
    with torch.no_grad():
        psi_final = physics_model.apply_boundary(model, x, state_n)
        for p in prev_states:
            overlap   = torch.trapz(
                psi_final.squeeze() * p.squeeze(), x.squeeze())
            psi_final -= overlap * p
        norm_val  = torch.sqrt(
            torch.trapz(psi_final.squeeze()**2, x.squeeze()) + 1e-12)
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
    print(f"{'='*60}")
    print(f"  开始训练: {model_name}")
    print(f"{'='*60}")

    physics_model.setup_grid()
    x          = physics_model.x
    x_np       = x.detach().cpu().numpy().flatten()
    num_states = CONFIG["num_states"]

    all_psi = []
    all_E   = []

    # ← 24版：保存全部四个态的历史（23版只保存 n=0,2）
    loss_history_for_plot = {}

    # ============================================================
    # 逐态训练
    # ============================================================
    for n in range(num_states):
        print(f"{'─'*50}")
        print(f"  训练 n={n} 态...")
        print(f"{'─'*50}")

        _, psi_n, E_n, history = train_one_state(physics_model, all_psi, n)


        # ── 符号对齐 ──────────────────────────────────────────
        psi_ex   = physics_model.exact_wavefunction(x, n)
        psi_n_np = psi_n.cpu().numpy().flatten()
        if np.trapz(psi_n_np * psi_ex, x_np) < 0:
            psi_n    = -psi_n
            psi_n_np = -psi_n_np

        all_psi.append(psi_n)
        all_E.append(E_n)

        # ← 24版：所有态均保存历史
        loss_history_for_plot[n] = {
            "adam_total":   history["adam_total"],
            "adam_ortho":   history["adam_ortho"],
            "lbfgs_total":  history["lbfgs_total"],
            "lbfgs_ortho":  history["lbfgs_ortho"],
            "n_adam":       history["n_adam"],
            "exact_energy": physics_model.exact_energy(n),
        }

        # ── 能量信息 ──────────────────────────────────────────
        E_ex      = physics_model.exact_energy(n)
        E_abs_err = abs(E_n - E_ex)
        E_rel_err = E_abs_err / abs(E_ex)

        print(f"  ✅ 能量结果  n={n}")
        print(f"     E_NN     = {E_n:.10f}")
        print(f"     E_exact  = {E_ex:.10f}")
        print(f"     |ΔE|     = {E_abs_err:.3e}")
        print(f"     相对误差  = {E_rel_err:.3e}")

        # ── 波函数 L2 相对误差 ────────────────────────────────
        psi_rel_err = compute_wavefunction_relative_error(
            psi_n_np, psi_ex, x_np)
        print(f"  📐 波函数误差  n={n}")
        print(f"     ‖ψ_NN − ψ_exact‖ / ‖ψ_exact‖ = {psi_rel_err:.3e}")

        # ── 节点分析 ──────────────────────────────────────────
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
    # 简谐振子 n=2 态节点位置误差示意图
    # ============================================================
    if isinstance(physics_model, HarmonicOscillator) and num_states > 2:
        plot_harmonic_n2_node_error(
            physics_model=physics_model,
            psi_n_tensor=all_psi[2],
            model_name=model_name
        )

    # ============================================================
    # 波函数对比图
    # ============================================================
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    plt.figure(figsize=(12, 7))
    for n in range(num_states):
        psi_nn = all_psi[n].cpu().numpy().flatten()
        psi_ex = physics_model.exact_wavefunction(x, n)
        if np.trapz(psi_nn * psi_ex, x_np) < 0:
            psi_nn = -psi_nn
        plt.plot(x_np, psi_nn, lw=1.5,         label=f"NN n={n}")
        # 每隔 5 个点画一个（数字越大越稀疏）
        step = 4  
        plt.plot(x_np[::step], psi_ex[::step], 'o', lw=1.5,  \
                label=f"Exact n={n}", markersize=3)

    plt.title(f"{model_name}: Neural Network vs Exact", fontsize=15)
    plt.xlabel("x")
    plt.ylabel(r'$\psi(x)$')
    plt.legend(fontsize=12, loc='lower left')
    if model_name == "Infinite Square Well":
        plt.xlim(0, 1)
    elif model_name == "Simple Harmonic Oscillator":
        plt.xlim(-6, 6)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    model_name_1 = model_name.replace(" ", "_")
    plt.savefig(f"{model_name_1}_compare.pdf", dpi=300)
    plt.show()

    # ============================================================
    # 汇总表格
    # ============================================================
    print(f"{'='*60}")
    print(f"  📊 {model_name} 汇总")
    print(f"{'='*60}")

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

        node_ok_str  = ("✓" if node_correct else "✗") \
                       if n_nodes_exact is not None else "?"
        node_err_str = f"{node_pos_err:.3e}" \
                       if node_pos_err is not None else "N/A"

        print(f"  {n:>3}  {E_n:>14.8f}  {E_ex:>14.8f}  "
              f"{E_abs:>10.3e}  {E_rel:>10.3e}  "
              f"{psi_rel:>10.3e}  {node_ok_str:^8}  {node_err_str:>10}")

    # ============================================================
    # 重叠矩阵
    # ============================================================
    print(f"{'='*60}")
    print(f"  📊 {model_name} 本征态重叠矩阵")
    print(f"{'='*60}")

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
    # 损失收敛曲线 2×2 子图              ← 24版修改
    # ============================================================
    print(f"{'='*60}")
    print(f"  📈 {model_name} 损失收敛曲线（2×2，n=0,1,2,3）")
    print(f"{'='*60}")
    plot_total_loss_curves(model_name, loss_history_for_plot)
    plot_ortho_loss_curves(model_name, loss_history_for_plot)

# ============================================================
# 全局设备与随机种子
# ============================================================
torch.manual_seed(0)
np.random.seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 主程序
# ============================================================
import time
if __name__ == "__main__":
    start_time = time.time()
    model1 = InfiniteSquareWell()
    train_and_plot("Infinite Square Well", model1)

    model2 = HarmonicOscillator()
    train_and_plot("Simple Harmonic Oscillator", model2)
    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f} seconds")
