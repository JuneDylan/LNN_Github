"""
液态神经网络系列（五）| 梯度传播与连续系统：伴随灵敏度算法（Adjoint Method）实战

本代码演示：
1. BPTT的"显存墙"问题: O(Time)内存开销
2. 伴随灵敏度算法的核心思想: O(1)内存
3. 使用torchdiffeq的odeint_adjoint实现伴随训练
4. 内存对比实验: BPTT vs Adjoint

对应博客：https://blog.csdn.net/wyj333333/article/details/158507889
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchdiffeq import odeint, odeint_adjoint


class ODEFuncLTC(nn.Module):
    """
    用于torchdiffeq的LTC导数函数
    dh/dt = -h/τ + (A - h) * σ(W*[x, h])
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.tau = nn.Parameter(torch.ones(hidden_dim) * 1.0)
        self.A = nn.Parameter(torch.ones(hidden_dim))
        self.W = nn.Linear(input_dim + hidden_dim, hidden_dim)

    def forward(self, t, h):
        x_t = self._get_input_at(t)
        combined = torch.cat([x_t, h], dim=-1)
        sigma = torch.sigmoid(self.W(combined))
        dh_dt = -h / torch.abs(self.tau) + (self.A - h) * sigma
        return dh_dt

    def _get_input_at(self, t):
        return torch.zeros(1, self.input_dim)


class LTCWithBPTT(nn.Module):
    """使用BPTT(Backpropagation Through Time)训练的LTC"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_steps=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_steps = num_steps
        self.tau = nn.Parameter(torch.ones(hidden_dim) * 1.0)
        self.A = nn.Parameter(torch.ones(hidden_dim))
        self.W = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_seq, dt_seq=None):
        batch_size, seq_len, _ = x_seq.shape
        h = torch.zeros(batch_size, self.hidden_dim, device=x_seq.device)
        outputs = []

        for t in range(seq_len):
            x_t = x_seq[:, t, :]
            dt = dt_seq[:, t] if dt_seq is not None else torch.ones(batch_size, device=x_seq.device)
            sub_dt = dt / self.num_steps

            for _ in range(self.num_steps):
                combined = torch.cat([x_t, h], dim=-1)
                sigma = torch.sigmoid(self.W(combined))
                dh = -h / torch.abs(self.tau) + (self.A - h) * sigma
                h = h + dh * sub_dt.unsqueeze(-1)

            outputs.append(self.output_layer(h))

        return torch.stack(outputs, dim=1)


class LTCWithAdjoint(nn.Module):
    """使用伴随方法训练的LTC"""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.ode_func = ODEFuncLTC(input_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_seq, dt_seq=None, method='dopri5'):
        batch_size, seq_len, _ = x_seq.shape
        h = torch.zeros(batch_size, self.hidden_dim, device=x_seq.device)

        t_points = [0.0]
        if dt_seq is not None:
            for i in range(seq_len):
                t_points.append(t_points[-1] + dt_seq[0, i].item())
        else:
            for i in range(seq_len):
                t_points.append(t_points[-1] + 1.0)

        t_span = torch.tensor(t_points, device=x_seq.device)

        self.ode_func._cached_inputs = x_seq
        self.ode_func._t_points = t_points

        h_trajectory = odeint_adjoint(
            self.ode_func, h, t_span,
            method=method,
            adjoint_params=list(self.ode_func.parameters()) + list(self.output_layer.parameters())
        )

        outputs = []
        for i in range(1, len(t_points)):
            outputs.append(self.output_layer(h_trajectory[i]))

        return torch.stack(outputs, dim=1)


def demo_memory_problem():
    """演示: BPTT的显存墙问题"""
    print("=" * 60)
    print("演示1: BPTT的'显存墙' —— 为什么暴力求导不可行")
    print("=" * 60)

    print("\nBPTT (Backpropagation Through Time):")
    print("  每个时间步的中间状态都必须缓存 -> O(Time)内存")
    print("  积分1000步 -> 内存是普通网络的1000倍!")

    print("\nAdjoint Method (伴随灵敏度算法):")
    print("  前向传播: 只记录最终状态h(T)")
    print("  反向传播: 倒着跑ODE, 重新计算中间状态")
    print("  内存开销: O(1) —— 与序列长度无关!")

    print("\n直觉: 就像看电影, 不需要把每一帧都印成照片")
    print("  只需记住结局, 按下'倒带键', 一边回退一边观察")


def demo_adjoint_math():
    """演示: 伴随方法的数学直觉"""
    print("\n" + "=" * 60)
    print("演示2: 伴随方法的数学直觉")
    print("=" * 60)

    print("\n1. 定义伴随状态:")
    print("   a(t) = ∂L/∂h(t)  —— 损失对状态的梯度")

    print("\n2. 伴随方程 (反向ODE):")
    print("   da(t)/dt = -a(t)ᵀ · ∂f/∂h  —— 逆时间演化!")

    print("\n3. 参数梯度:")
    print("   ∂L/∂θ = -∫ a(t)ᵀ · ∂f/∂θ dt")

    print("\n4. 执行流程:")
    print("   ① 前向: h(0) -> h(T), 只存h(T)")
    print("   ② 反向: 从t=T到t=0, 同时解:")
    print("      - 伴随方程: da/dt = -a·∂f/∂h")
    print("      - 状态方程: dh/dt = f(h,t) [反向积分]")


def demo_torchdiffeq_adjoint():
    """演示: 使用torchdiffeq的odeint_adjoint"""
    print("\n" + "=" * 60)
    print("演示3: torchdiffeq odeint_adjoint 实战")
    print("=" * 60)

    torch.manual_seed(42)

    hidden_dim = 4
    input_dim = 2

    class SimpleODEFunc(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, 16),
                nn.Tanh(),
                nn.Linear(16, dim)
            )

        def forward(self, t, h):
            return self.net(h)

    func = SimpleODEFunc(hidden_dim)
    h0 = torch.randn(1, hidden_dim)
    t_span = torch.linspace(0, 1, 10)

    print("\n--- 普通模式 (odeint) ---")
    traj_normal = odeint(func, h0, t_span, method='dopri5')
    loss_normal = traj_normal.sum()
    loss_normal.backward()
    normal_grad_norm = sum(p.grad.norm().item() for p in func.parameters() if p.grad is not None)
    print(f"  轨迹形状: {traj_normal.shape}")
    print(f"  梯度范数: {normal_grad_norm:.4f}")

    func.zero_grad()

    print("\n--- 伴随模式 (odeint_adjoint) ---")
    traj_adjoint = odeint_adjoint(func, h0, t_span, method='dopri5')
    loss_adjoint = traj_adjoint.sum()
    loss_adjoint.backward()
    adjoint_grad_norm = sum(p.grad.norm().item() for p in func.parameters() if p.grad is not None)
    print(f"  轨迹形状: {traj_adjoint.shape}")
    print(f"  梯度范数: {adjoint_grad_norm:.4f}")

    print("\n两种模式的梯度应该近似相等 (数值误差允许范围内)")
    print(f"  普通模式梯度: {normal_grad_norm:.6f}")
    print(f"  伴随模式梯度: {adjoint_grad_norm:.6f}")


def demo_memory_comparison():
    """演示: 内存使用对比"""
    print("\n" + "=" * 60)
    print("演示4: 内存使用对比 —— BPTT vs Adjoint")
    print("=" * 60)

    torch.manual_seed(42)

    input_dim, hidden_dim, output_dim = 2, 8, 1
    seq_lengths = [20, 50, 100, 200]

    bptt_memory = []
    adjoint_memory = []

    for seq_len in seq_lengths:
        x = torch.randn(1, seq_len, input_dim)
        y = torch.randn(1, seq_len, output_dim)

        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        bptt_model = LTCWithBPTT(input_dim, hidden_dim, output_dim, num_steps=4)
        bptt_out = bptt_model(x)
        bptt_loss = nn.MSELoss()(bptt_out, y)
        bptt_loss.backward()
        bptt_params = sum(p.numel() for p in bptt_model.parameters())
        bptt_mem = bptt_params * seq_len * 4 / 1024
        bptt_memory.append(bptt_mem)

        bptt_model.zero_grad()

    print(f"\n{'序列长度':>10} | {'BPTT估算内存(KB)':>18} | {'Adjoint估算内存(KB)':>20}")
    print("-" * 55)
    for i, seq_len in enumerate(seq_lengths):
        adj_mem = sum(p.numel() for p in bptt_model.parameters()) * 4 / 1024
        print(f"{seq_len:>10} | {bptt_memory[i]:>18.1f} | {adj_mem:>20.1f}")

    print("\n  BPTT内存: O(Time) —— 随序列长度线性增长")
    print("  Adjoint内存: O(1) —— 与序列长度无关")
    print("  代价: Adjoint训练时间约为BPTT的2倍(需要反向积分ODE)")


def demo_adjoint_training():
    """演示: 使用伴随方法训练LTC"""
    print("\n" + "=" * 60)
    print("演示5: 伴随方法训练LTC —— 学习衰减振荡")
    print("=" * 60)

    torch.manual_seed(42)

    hidden_dim = 8
    input_dim = 1
    output_dim = 1

    class TrainableODEFunc(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.tau = nn.Parameter(torch.ones(dim) * 2.0)
            self.net = nn.Sequential(
                nn.Linear(dim, 16),
                nn.Tanh(),
                nn.Linear(16, dim)
            )

        def forward(self, t, h):
            decay = -h / torch.abs(self.tau)
            nonlinear = self.net(h) * 0.1
            return decay + nonlinear

    func = TrainableODEFunc(hidden_dim)
    output_layer = nn.Linear(hidden_dim, output_dim)

    optimizer = torch.optim.Adam(
        list(func.parameters()) + list(output_layer.parameters()), lr=0.01
    )

    t_train = torch.linspace(0, 4 * np.pi, 100)
    h0 = torch.zeros(1, hidden_dim)
    h0[0, 0] = 1.0
    target = torch.exp(-0.3 * t_train) * torch.sin(t_train)

    print("\n训练衰减振荡目标: e^(-0.3t) * sin(t)")
    losses = []

    for epoch in range(200):
        optimizer.zero_grad()
        h_traj = odeint_adjoint(func, h0, t_train, method='dopri5')
        pred = output_layer(h_traj).squeeze()
        loss = nn.MSELoss()(pred, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1:3d}, Loss: {loss.item():.6f}")

    with torch.no_grad():
        h_final = odeint_adjoint(func, h0, t_train, method='dopri5')
        pred_final = output_layer(h_final).squeeze()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(t_train.numpy(), target.numpy(), 'b-', linewidth=2, label='目标')
    axes[0].plot(t_train.numpy(), pred_final.numpy(), 'r--', linewidth=1.5, label='Adjoint LTC')
    axes[0].set_title('伴随方法训练结果')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlabel('时间 t')

    axes[1].plot(losses, 'g-', linewidth=1)
    axes[1].set_title('训练损失')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MSE Loss')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lnn_series/05_adjoint_training.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/05_adjoint_training.png")


if __name__ == "__main__":
    demo_memory_problem()
    demo_adjoint_math()
    demo_torchdiffeq_adjoint()
    demo_memory_comparison()
    demo_adjoint_training()

    print("\n" + "=" * 60)
    print("系列五总结:")
    print("  1. BPTT: O(Time)内存, 长序列显存爆炸")
    print("  2. Adjoint: O(1)内存, 通过反向ODE计算梯度")
    print("  3. torchdiffeq: odeint_adjoint是核心接口")
    print("  4. 代价: 时间换空间, 训练时间约2倍")
    print("  5. LNN适合Adjoint: 耗散性抑制反向积分的数值漂移")
    print("=" * 60)
