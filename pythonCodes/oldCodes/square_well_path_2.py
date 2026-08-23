# ===================== 修复 OMP 冲突 =====================
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ======================================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. 基础设置
# ============================================================
torch.manual_seed(0)
np.random.seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 自然单位制
hbar = 1.0
m = 1.0
L = 1.0

# 采样点
N = 1000
x = torch.linspace(0.0, 1.0, N, device=device).view(-1, 1)
x.requires_grad_(True)
dx = 1.0 / (N - 1)

# ============================================================
# 2. 神经网络模型（和你原来完全一样）
# ============================================================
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

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        f = self.net(x)
        psi = x * (1.0 - x) * f
        return psi

# ============================================================
# 3. 能量泛函（完全沿用你的原版公式）
# ============================================================
def energy_functional(model, x):
    psi = model(x)
    
    dpsi_dx = torch.autograd.grad(
        outputs=psi,
        inputs=x,
        grad_outputs=torch.ones_like(psi),
        create_graph=True,
        retain_graph=True
    )[0]

    integral_psi2 = torch.trapz(psi**2, x, dim=0)
    integral_dpsi2 = torch.trapz(dpsi_dx**2, x, dim=0)

    norm = integral_psi2
    kinetic = 0.5 * integral_dpsi2
    energy = kinetic / norm

    return energy, psi

# ============================================================
# 4. 训练单个本征态（带正交约束，用于激发态）
# ============================================================
def train_one_state(prev_states):
    model = WaveNet(hidden_dim=64, depth=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    for epoch in range(15000):
        optimizer.zero_grad()
        energy, psi = energy_functional(model, x)

        # 归一化
        psi_norm = psi / torch.sqrt(torch.trapz(psi**2, x, dim=0) + 1e-8)
        
        # 正交损失 —— 修复维度，全部展平为标量
        ortho_loss = torch.tensor(0.0, device=device)
        for p in prev_states:
            # 关键修复：展平所有维度，确保 overlap 是纯标量
            overlap = torch.trapz(psi_norm.squeeze() * p.squeeze(), x.squeeze())
            ortho_loss = ortho_loss + overlap ** 2

        # 总损失
        loss = energy + 500.0 * ortho_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if epoch % 2000 == 0:
            print(f"Epoch {epoch:5d} | Energy = {energy.item():.8f} | Ortho loss = {ortho_loss.item():.3e}")

    # 输出最终波函数
    with torch.no_grad():
        psi_final = model(x)
        psi_final = psi_final / torch.sqrt(torch.trapz(psi_final**2, x, dim=0))
    
    return model, psi_final.detach(), energy.item()

# ============================================================
# 5. 依次训练 n=1,2,3,4,5
# ============================================================
num_states = 4  # 你要 n=1,2,3,4，这里设为 4
all_psi = []
all_E = []

print("==== 开始计算无限深方势阱 n=1~4 本征态 ====\n")

for n in range(1, num_states+1):
    print(f"训练第 {n} 态...")
    
    # 训练
    model_n, psi_n, E_n = train_one_state(all_psi)
    
    # 符号修正
    psi_exact_n = torch.sqrt(torch.tensor(2.0, device=device)) * torch.sin(n * np.pi * x)
    overlap = torch.trapz(psi_n.squeeze() * psi_exact_n.squeeze(), x.squeeze())
    if overlap < 0:
        psi_n = -psi_n
    
    # 保存
    all_psi.append(psi_n)
    all_E.append(E_n)
    
    E_exact = n**2 * np.pi**2 / 2.0
    print(f"n={n} | 计算能量: {E_n:.8f} | 精确能量: {E_exact:.8f} | 误差: {abs(E_n-E_exact):.2e}\n")

# ============================================================
# 绘图
# ============================================================
# ============================================================
# 绘图：数值解与解析解对比，并保存为 PNG
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 注意：x 开启了 requires_grad，所以转 numpy 前要 detach()
x_np = x.detach().cpu().numpy().flatten()

# ------------------------------------------------------------
# 1. 总图：n=1~4 数值解和解析解对比
# ------------------------------------------------------------
plt.figure(figsize=(12, 7))

for n in range(1, num_states + 1):
    # 神经网络数值解
    psi_nn = all_psi[n - 1].detach().cpu().numpy().flatten()

    # 解析解：sqrt(2) sin(n pi x)
    psi_exact = np.sqrt(2.0) * np.sin(n * np.pi * x_np)

    # 画图
    plt.plot(
        x_np,
        psi_nn,
        linewidth=2,
        label=f"NN 数值解 n={n}"
    )

    plt.plot(
        x_np,
        psi_exact,
        "--",
        linewidth=2,
        label=f"解析解 n={n}"
    )

plt.title("无限深方势阱本征态：神经网络数值解与解析解对比", fontsize=14)
plt.xlabel("x", fontsize=12)
plt.ylabel(r"$\psi_n(x)$", fontsize=12)
plt.legend(fontsize=10, ncol=2)
plt.grid(alpha=0.3)
plt.tight_layout()

# 保存总图
plt.savefig("infinite_well_wavefunctions_compare.png", dpi=300, bbox_inches="tight")
plt.show()


# ------------------------------------------------------------
# 2. 分别保存每一个本征态的对比图
# ------------------------------------------------------------
for n in range(1, num_states + 1):
    plt.figure(figsize=(8, 5))

    # 神经网络数值解
    psi_nn = all_psi[n - 1].detach().cpu().numpy().flatten()

    # 解析解
    psi_exact = np.sqrt(2.0) * np.sin(n * np.pi * x_np)

    # 计算波函数 L2 误差
    wave_error = np.sqrt(np.trapz((psi_nn - psi_exact) ** 2, x_np))

    plt.plot(
        x_np,
        psi_nn,
        linewidth=2.5,
        label="NN 数值解"
    )

    plt.plot(
        x_np,
        psi_exact,
        "--",
        linewidth=2.5,
        label="解析解"
    )

    plt.title(        f"无限深方势阱 n={n} 态对比"
        f"L2 波函数误差 = {wave_error:.3e}",
        fontsize=13
    )
    plt.xlabel("x", fontsize=12)
    plt.ylabel(r"$\psi_n(x)$", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = f"infinite_well_n{n}_compare.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"已保存图片：{filename}")

# ============================================================
# 最终能量表
# ============================================================
print("\n========== 最终结果汇总 ==========")
for n, E_pred in enumerate(all_E, 1):
    E_exact = n**2 * np.pi**2 / 2.0
    print(f"n={n} | E_神经网络={E_pred:.8f} | E_精确={E_exact:.8f} | 误差={abs(E_pred-E_exact):.2e}")