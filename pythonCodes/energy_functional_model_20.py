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
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']  # 文泉驿正黑
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ============================================================
# ✅ 全局配置文件: 所有参数都在这里，统一管理
# ============================================================
CONFIG = {
    # 物理常数
    "hbar": 1.0,
    "mass": 1.0,

    # 简谐振子参数
    "harmonic_k": 1.0,
    "harmonic_x_range": (-6.0, 6.0),
    "harmonic_N_grid": 1000,

    # 无限深方势阱参数
    "square_well_L": 1.0,
    "square_well_N_grid": 1000,

    # 神经网络结构
    "net_hidden_dim": 64,
    "net_depth": 4, # 1* 64* 64* 1

    # 训练参数
    "adam_epochs": 15000,
    "adam_lr": 1e-4,
    "lbfgs_steps": 100,
    "lbfgs_lr": 0.5,
    "ortho_weight": 1000.0,  # 正交惩罚权重

    # 打印
    "print_every_adam": 500,
    "print_every_lbfgs": 5,

    # 计算本征态数量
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

# ============================================================
# 简谐振子（参数来自 CONFIG）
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
            psi = (2 * x_np**3 - 3.0*x_np) * gauss
        else:
            raise NotImplementedError("只支持 n=0,1,2,3")
        norm = np.sqrt(np.trapz(psi**2, x_np))
        return psi / norm

    def apply_boundary(self, model, x):
        f = model(x)
        envelope = torch.exp(-0.5 * x**2)
        return envelope * f

# ============================================================
# 无限深方势阱（参数来自 CONFIG）
# ============================================================
class InfiniteSquareWell(QuantumModel):
    def __init__(self):
        super().__init__()
        self.L = CONFIG["square_well_L"]

    def setup_grid(self):
        self.N = CONFIG["square_well_N_grid"]
        # 修改：网格从 0 到 L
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
        # 修改：坐标直接使用 x，范围为 [0, L]
        psi = np.sqrt(2 / self.L) * np.sin(n_phys * np.pi * x_np / self.L)
        return psi

    def apply_boundary(self, model, x):
        f = model(x)
        # 修改：边界因子在 x=0 和 x=L 处为零
        boundary = x * (self.L - x)
        # 归一化边界因子，避免数值过大或过小
        boundary = boundary / (self.L / 2) ** 2
        return f * boundary


# ============================================================
# 神经网络（参数来自 CONFIG）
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
    raw = model(x)
    psi = physics_model.apply_boundary(model, x)

    dpsi_dx = torch.autograd.grad(
        outputs=psi, inputs=x, grad_outputs=torch.ones_like(psi),
        create_graph=True, retain_graph=True
    )[0]

    kinetic = 0.5 * torch.trapz(dpsi_dx**2, x, dim=0)
    V = physics_model.potential(x)
    potential = torch.trapz(V * psi**2, x, dim=0)
    total = kinetic + potential
    norm = torch.trapz(psi**2, x, dim=0)
    energy = total / norm
    return energy, psi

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
            overlap = torch.trapz(psi_norm.squeeze() * p.squeeze(), x.squeeze())
            ortho_loss += overlap**2

        ortho_weight = CONFIG["ortho_weight"] if len(prev_states) > 0 else 0.0
        loss = energy.squeeze() + ortho_weight * ortho_loss.squeeze()
        return loss, energy.squeeze(), ortho_loss.squeeze()

    # Adam
    adam_opt = optim.Adam(model.parameters(), lr=CONFIG["adam_lr"])
    for epoch in range(CONFIG["adam_epochs"]):
        adam_opt.zero_grad()
        loss, e, ortho = compute_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam_opt.step()

        if epoch % CONFIG["print_every_adam"] == 0:
            print(f"  [Adam] Epoch {epoch:5d} | "
                  f"Total_loss = {loss.item():.8f} | "
                  f"Energy = {e.item():.8f} | "
                  f"Ortho_loss = {ortho.item():.3e}")

    # L-BFGS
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
            print(f"  [LBFGS] Step {step:4d} | "
                  f"Total_loss = {loss_now.item():.10f} | "
                  f"Energy = {e_now.item():.10f} | "
                  f"Ortho_loss = {ortho_now.item():.3e}")

    # 最终正交化 + 归一化
    with torch.no_grad():
        psi_final = physics_model.apply_boundary(model, x)
        for p in prev_states:
            overlap = torch.trapz(psi_final.squeeze() * p.squeeze(), x.squeeze())
            psi_final -= overlap * p

        psi_sq = psi_final.squeeze()
        x_sq = x.squeeze()
        norm_val = torch.sqrt(torch.trapz(psi_sq**2, x_sq) + 1e-12)
        psi_final = psi_final / norm_val

    e_final, _ = energy_functional(model, x, physics_model)
    return model, psi_final.detach(), e_final.item()

# ============================================================
# 统一训练 + 绘图
# ============================================================
def train_and_plot(model_name, physics_model):
    print(f"\n===== 开始训练: {model_name} =====")
    physics_model.setup_grid()
    x = physics_model.x

    all_psi = []
    all_E = []
    x_np = x.detach().cpu().numpy().flatten()
    num_states = CONFIG["num_states"]

    for n in range(num_states):
        print(f"\n训练 n={n} 态...")
        _, psi_n, E_n = train_one_state(physics_model, all_psi)

        psi_ex = physics_model.exact_wavefunction(x, n)
        psi_n_np = psi_n.cpu().numpy().flatten()
        if np.trapz(psi_n_np * psi_ex, x_np) < 0:
            psi_n = -psi_n

        all_psi.append(psi_n)
        all_E.append(E_n)
        E_ex = physics_model.exact_energy(n)
        print(f"✅ n={n} | NN_energy={E_n:.8f} | Exact_energy={E_ex:.8f} | Error={abs(E_n-E_ex):.2e} \
               | Rel_Error={abs(E_n-E_ex)/abs(E_ex):.2e}")

    plt.figure(figsize=(12, 7))
    for n in range(num_states):
        psi_nn = all_psi[n].cpu().numpy().flatten()
        psi_ex = physics_model.exact_wavefunction(x, n)
        if np.trapz(psi_nn * psi_ex, x_np) < 0:
            psi_nn = -psi_nn

        plt.plot(x_np, psi_nn, lw=2, label=f"NN n={n}")
        plt.plot(x_np, psi_ex, '--', lw=2, label=f"Exact n={n}")

    plt.title(f"{model_name}: neural-network vs Exact", fontsize=14)
    plt.xlabel("x")
    plt.ylabel("ψ(x)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{model_name}_compare.pdf", dpi=300)
    plt.show()

    print(f"\n📊 {model_name} Energy: ")
    for n, e in enumerate(all_E):
        E_ex = physics_model.exact_energy(n)
        E_n = e
        print(f"n={n} | E_NN={E_n:.6f} | E_exact={E_ex:.6f} \
               | Error={abs(E_n-E_ex)}  | Rel_Error={abs(E_n-E_ex)/abs(E_ex):.2e}")

# ============================================================
# 全局设备
# ============================================================
torch.manual_seed(0)
np.random.seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    # 训练无限深方势阱
    model1 = InfiniteSquareWell()
    train_and_plot("infinite_square_well", model1)

    # 训练简谐振子
    model2 = HarmonicOscillator()
    train_and_plot("simple_harmonic_oscillator", model2)