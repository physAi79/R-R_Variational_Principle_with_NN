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

# 无限深方势阱基态精确能量
E1_exact = np.pi**2 / 2.0

# ============================================================
# 2. 神经网络模型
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

model = WaveNet(hidden_dim=64, depth=4).to(device)

# ============================================================
# 3. 采样点
# ============================================================
N = 1000
x = torch.linspace(0.0, 1.0, N, device=device).view(-1, 1)
x.requires_grad_(True)
dx = 1.0 / (N - 1)

# ============================================================
# 4. 能量泛函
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

    return energy, norm, psi, dpsi_dx

# ============================================================
# 5. 训练
# ============================================================
optimizer = optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 15000
print_every = 1000
energy_history = []

print("==== 训练开始 ====\n")
for epoch in range(1, num_epochs + 1):
    optimizer.zero_grad()
    energy, norm, psi, dpsi_dx = energy_functional(model, x)
    loss = energy

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    energy_history.append(energy.item())

    if epoch % print_every == 0:
        err = abs(energy.item() - E1_exact)
        print(f"Epoch {epoch:5d} | Energy = {energy.item():.8f} | "
              f"Exact = {E1_exact:.8f} | Error = {err:.3e}")

# ============================================================
# 绘图
# ============================================================
model.eval()
with torch.no_grad():
    x_plot = torch.linspace(0.0, 1.0, 1000, device=device).view(-1, 1)
    psi_pred = model(x_plot)
    norm_pred = torch.sqrt(torch.trapz(psi_pred**2, x_plot, dim=0))
    psi_pred = psi_pred / norm_pred

x_np = x_plot.cpu().numpy().flatten()
psi_np = psi_pred.cpu().numpy().flatten()
psi_exact = np.sqrt(2.0) * np.sin(np.pi * x_np)

if np.vdot(psi_np, psi_exact) < 0:
    psi_np = -psi_np

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(8, 4.5))
plt.plot(x_np, psi_np, label="神经网络解", linewidth=2.5)
plt.plot(x_np, psi_exact, '--', label="解析解", linewidth=2.5)
plt.xlabel("$x$")
plt.ylabel(r"$\psi(x)$")
plt.title("无限深方势阱基态波函数")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(8, 4.5))
plt.plot(energy_history, label="训练能量")
plt.axhline(E1_exact, c='r', ls='--', label="精确能量")
plt.xlabel("Epoch")
plt.ylabel("Energy")
plt.legend()
plt.show()

print("\n==== 最终结果 ====")
print(f"预测能量 : {energy_history[-1]:.10f}")
print(f"精确能量 : {E1_exact:.10f}")
print(f"绝对误差 : {abs(energy_history[-1] - E1_exact):.3e}")