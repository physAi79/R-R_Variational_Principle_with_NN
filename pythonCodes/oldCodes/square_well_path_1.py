# ========== 修复 OMP 冲突错误 ==========
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ======================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# 解决中文绘图乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 随机种子
torch.manual_seed(1)
np.random.seed(1)

# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 采样点
N = 1000
x = torch.linspace(0.0, 1.0, N, device=device).view(-1, 1)
x.requires_grad_(True)
dx = 1.0 / (N - 1)

# 神经网络模型
class WaveNet(nn.Module):
    def __init__(self, hidden_dim=64, depth=4):
        super().__init__()
        layers = []
        layers.append(nn.Linear(1, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        f = self.net(x)
        return x * (1.0 - x) * f

# 离散归一化
def normalize_discrete(psi):
    norm = torch.sqrt(torch.sum(psi**2) * dx + 1e-8)
    return psi / (norm + 1e-8)

# 能量泛函
def energy_functional(model, x):
    psi = model(x)

    dpsi_dx = torch.autograd.grad(
        outputs=psi,
        inputs=x,
        grad_outputs=torch.ones_like(psi),
        create_graph=True,
        retain_graph=True
    )[0]

    norm = torch.sum(psi**2) * dx
    kinetic = 0.5 * torch.sum(dpsi_dx**2) * dx
    energy = kinetic / (norm + 1e-8)

    return energy, psi

# 训练单个本征态（自动判断是否需要正交损失）
def train_state(previous_states, epochs=12000, lr=1e-4, penalty=300.0):
    model = WaveNet(hidden_dim=64, depth=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    energy_history = []

    # 判断：是否需要正交损失
    use_ortho = len(previous_states) > 0

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        energy, psi = energy_functional(model, x)
        psi_normed = normalize_discrete(psi)

        # ===================== 核心修复 =====================
        if use_ortho:
            ortho_loss = torch.tensor(0.0, device=device)
            for prev in previous_states:
                overlap = torch.sum(psi_normed * prev) * dx
                ortho_loss += overlap**2
            loss = energy + penalty * ortho_loss
        else:
            # n=1 时：无正交损失
            ortho_loss = torch.tensor(0.0, device=device)
            loss = energy
        # ====================================================

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        energy_history.append(energy.item())

        if epoch % 2000 == 0:
            print(f"Epoch {epoch:5d} | Energy = {energy.item():.8f} | Ortho loss = {ortho_loss.item():.3e}")

    with torch.no_grad():
        psi_final = model(x)
        psi_final = normalize_discrete(psi_final)

    final_energy = energy_history[-1]
    return model, psi_final.detach(), final_energy, energy_history

# ===================== 主程序 =====================
num_states = 3
previous_states = []
models = []
energies = []

print("========== 开始计算无限深势阱前 3 个本征态 ==========\n")

for n in range(1, num_states + 1):
    print(f"\n========== 训练第 n = {n} 态 ==========")
    model_n, psi_n, E_n, hist_n = train_state(
        previous_states,
        epochs=15000,
        lr=1e-4,
        penalty=300.0
    )

    # 绘制每个态的能量收敛曲线
    plt.figure(figsize=(8, 4.5))
    plt.plot(hist_n, label=f"n={n} 训练能量")
    exact_e = n**2 * np.pi**2 / 2.0
    plt.axhline(exact_e, c='r', ls='--', label=f"n={n} 精确能量")
    plt.xlabel("Epoch")
    plt.ylabel("Energy")
    plt.title(f"n={n} 能量收敛曲线")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

    # 符号修正
    exact_n = torch.sqrt(torch.tensor(2.0, device=device)) * torch.sin(n * np.pi * x)
    if torch.sum(psi_n * exact_n) * dx < 0:
        psi_n = -psi_n

    previous_states.append(psi_n)
    models.append(model_n)
    energies.append(E_n)

    exact_energy = n**2 * np.pi**2 / 2.0
    print(f"\nn={n} 结果：")
    print(f"预测能量 = {E_n:.8f}")
    print(f"精确能量 = {exact_energy:.8f}")
    print(f"误差     = {abs(E_n - exact_energy):.3e}")

# ===================== 波函数绘图 =====================
x_np = x.detach().cpu().numpy().flatten()

plt.figure(figsize=(10, 6))
for n in range(1, num_states + 1):
    psi_np = previous_states[n-1].cpu().numpy().flatten()
    exact_np = np.sqrt(2.0) * np.sin(n * np.pi * x_np)
    plt.plot(x_np, psi_np, label=f"NN 解 n={n}", linewidth=2.5)
    plt.plot(x_np, exact_np, '--', label=f"解析解 n={n}", linewidth=1.5)

plt.xlabel("$x$")
plt.ylabel(r"$\psi_n(x)$")
plt.title("无限深方势阱前 3 个本征态（神经网络变分法）")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ===================== 最终能量表 =====================
print("\n==================== 最终能量表 ====================")
for n, E_pred in enumerate(energies, start=1):
    E_exact = n**2 * np.pi**2 / 2.0
    print(f"n={n} | E神经网络={E_pred:.8f} | E精确={E_exact:.8f} | 误差={abs(E_pred-E_exact):.3e}")