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
# 1. 一维简谐振子模型设置
# ============================================================
torch.manual_seed(0)
np.random.seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

hbar = 1.0
m = 1.0
k = 1.0

N = 1000
x = torch.linspace(-6.0, 6.0, N, device=device).view(-1, 1)
x.requires_grad_(True)
dx = 12.0 / (N - 1)

def exact_energy(n):
    omega = np.sqrt(k / m)
    return (n + 0.5) * hbar * omega

# ============================================================
# 2. 神经网络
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
        envelope = torch.exp(-0.5 * x**2)
        psi = envelope * f
        return psi



# ============================================================
# 3. 能量泛函（瑞利商）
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

    kinetic = 0.5 * torch.trapz(dpsi_dx**2, x, dim=0)
    V = 0.5 * k * x**2
    potential = torch.trapz(V * psi**2, x, dim=0)
    total = kinetic + potential
    norm = torch.trapz(psi**2, x, dim=0)
    energy = total / norm

    return energy, psi

# ============================================================
# 4. 训练单个本征态
# ============================================================
# ============================================================
# 4. 训练单个本征态：Adam 粗训练 + L-BFGS 精修
# ============================================================
def train_one_state(prev_states):
    model = WaveNet(hidden_dim=64, depth=4).to(device)

    # --------------------------------------------------------
    # 一个统一的 loss 计算函数
    # --------------------------------------------------------
    def compute_loss():
        energy, psi = energy_functional(model, x)

        # 归一化当前波函数，用于正交约束
        norm = torch.trapz(psi**2, x, dim=0)
        psi_norm = psi / torch.sqrt(norm + 1e-8)

        # 正交惩罚项
        ortho_loss = torch.tensor(0.0, device=device)

        for p in prev_states:
            overlap = torch.trapz(
                psi_norm.squeeze() * p.squeeze(),
                x.squeeze()
            )
            ortho_loss = ortho_loss + overlap**2

        # 正交权重
        loss = energy.squeeze() + 5000.0 * ortho_loss.squeeze()

        return loss, energy.squeeze(), ortho_loss.squeeze()

    # ========================================================
    # 第一阶段：Adam 粗训练
    # ========================================================
    adam_epochs = 15000
    adam_optimizer = optim.Adam(model.parameters(), lr=1e-4)

    print("  ---- Adam 粗训练开始 ----")

    for epoch in range(adam_epochs):
        adam_optimizer.zero_grad()

        loss, energy, ortho_loss = compute_loss()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        adam_optimizer.step()

        if epoch % 2000 == 0:
            print(
                f"  [Adam] Epoch {epoch:5d} | "
                f"Energy = {energy.item():.8f} | "
                f"Ortho loss = {ortho_loss.item():.3e} | "
                f"Loss = {loss.item():.8f}"
            )

    print("  ---- Adam 粗训练结束 ----")

    # ========================================================
    # 第二阶段：L-BFGS 精修
    # ========================================================
    print("  ---- L-BFGS 精修开始 ----")

    lbfgs_optimizer = optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=20,
        max_eval=25,
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
        history_size=100,
        line_search_fn="strong_wolfe"
    )

    lbfgs_steps = 300

    for step in range(lbfgs_steps):

        def closure():
            lbfgs_optimizer.zero_grad()

            loss, energy, ortho_loss = compute_loss()

            loss.backward()

            return loss

        loss = lbfgs_optimizer.step(closure)

        if step % 20 == 0:
            # 注意：这里不能用 torch.no_grad()
            # 因为 energy_functional 里面需要 autograd.grad
            loss_now, energy_now, ortho_now = compute_loss()

            print(
                f"  [L-BFGS] Step {step:4d} | "
                f"Energy = {energy_now.item():.10f} | "
                f"Ortho loss = {ortho_now.item():.3e} | "
                f"Loss = {loss_now.item():.10f}"
            )

    print("  ---- L-BFGS 精修结束 ----")

    # ========================================================
    # 最终波函数：Gram-Schmidt 正交化 + 归一化
    # ========================================================
    with torch.no_grad():
        psi_final = model(x)

        # 对之前已经得到的态做 Gram-Schmidt 正交化
        for p in prev_states:
            overlap = torch.trapz(
                psi_final.squeeze() * p.squeeze(),
                x.squeeze()
            )
            psi_final = psi_final - overlap * p

        # 重新归一化
        psi_final = psi_final / torch.sqrt(
            torch.trapz(psi_final.squeeze()**2, x.squeeze()) + 1e-12
        )

    # 最终能量
    energy_final, _ = energy_functional(model, x)

    return model, psi_final.detach(), energy_final.item()

# ============================================================
# 5. 训练 n=0,1,2
# ============================================================
num_states = 3
all_psi = []
all_E = []

print("==== 一维简谐振子 n=0,1,2 本征态计算 ====\n")

for n in range(num_states):
    print(f"训练第 n = {n} 态...")
    model_n, psi_n, E_n = train_one_state(all_psi)

    gauss = torch.exp(-0.5 * x**2)
    if n == 0:
        psi_exact = gauss
    elif n == 1:
        psi_exact = x * gauss
    else:
        psi_exact = (2 * x**2 - 1) * gauss

    psi_exact = psi_exact / torch.sqrt(torch.trapz(psi_exact**2, x, dim=0))

    # ✅ 最终修复：确保积分输出标量
    overlap = torch.trapz(psi_n * psi_exact, x, dim=0).item()
    if overlap < 0:
        psi_n = -psi_n

    all_psi.append(psi_n)
    all_E.append(E_n)

    E_exact = exact_energy(n)
    print(f"n={n} | 计算能量: {E_n:.8f} | 精确: {E_exact:.8f} | 误差: {abs(E_n-E_exact):.2e}\n")

# ============================================================
# 绘图
# ============================================================
# ============================================================
# 绘图：数值解与解析解对比，并保存为 PNG
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

x_np = x.detach().cpu().numpy().flatten()

# ------------------------------------------------------------
# 定义简谐振子解析波函数
# 这里使用和你前面一致的形式，并在 [-4,4] 上数值归一化
# ------------------------------------------------------------
def exact_psi_np(n, x_np):
    gauss = np.exp(-0.5 * x_np**2)

    if n == 0:
        psi = gauss
    elif n == 1:
        psi = x_np * gauss
    elif n == 2:
        psi = (2.0 * x_np**2 - 1.0) * gauss
    else:
        raise ValueError("当前 exact_psi_np 只写了 n=0,1,2")

    # 在当前计算区间 [-4,4] 上归一化
    norm = np.sqrt(np.trapz(psi**2, x_np))
    psi = psi / norm

    return psi


# ------------------------------------------------------------
# 1. 总图：n=0,1,2 数值解与解析解对比
# ------------------------------------------------------------
plt.figure(figsize=(12, 7))

for n in range(num_states):
    # 神经网络数值解
    psi_nn = all_psi[n].detach().cpu().numpy().flatten()

    # 解析解
    psi_exact = exact_psi_np(n, x_np)

    # 再做一次符号对齐，确保画图时方向一致
    overlap = np.trapz(psi_nn * psi_exact, x_np)
    if overlap < 0:
        psi_nn = -psi_nn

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

plt.title("一维简谐振子本征态：神经网络数值解与解析解对比", fontsize=14)
plt.xlabel("x", fontsize=12)
plt.ylabel(r"$\psi_n(x)$", fontsize=12)
plt.legend(fontsize=10, ncol=2)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("harmonic_oscillator_wavefunctions_compare.png", dpi=300, bbox_inches="tight")
plt.show()

print("已保存图片：harmonic_oscillator_wavefunctions_compare.png")


# ------------------------------------------------------------
# 2. 分别保存每一个本征态的对比图
# ------------------------------------------------------------
for n in range(num_states):
    plt.figure(figsize=(8, 5))

    # 神经网络数值解
    psi_nn = all_psi[n].detach().cpu().numpy().flatten()

    # 解析解
    psi_exact = exact_psi_np(n, x_np)

    # 符号对齐
    overlap = np.trapz(psi_nn * psi_exact, x_np)
    if overlap < 0:
        psi_nn = -psi_nn

    # 计算 L2 波函数误差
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

    plt.title(
    f"一维简谐振子 n={n} 态对比"
    f"L2 波函数误差 = {wave_error:.3e}",
    fontsize=13)

    plt.xlabel("x", fontsize=12)
    plt.ylabel(r"$\psi_n(x)$", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = f"harmonic_oscillator_n{n}_compare.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"已保存图片：{filename}")


# ============================================================
# 结果表
# ============================================================
print("\n========== 最终能量表 ==========")
for n, E_pred in enumerate(all_E):
    E_exact = exact_energy(n)
    print(f"n={n} | E_NN={E_pred:.6f} | E_exact={E_exact:.6f}")