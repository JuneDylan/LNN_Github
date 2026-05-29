"""
液态神经网络系列（二）| 数学引擎：常微分方程与 Neural ODE

本代码演示：
1. 从ResNet残差连接到Neural ODE的连续极限
2. 手写Euler/RK4求解器理解ODE求解过程
3. 使用torchdiffeq实现Neural ODE
4. 向量场可视化：隐藏状态的"流动"轨迹

对应博客：https://blog.csdn.net/wyj333333/article/details/156561518
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchdiffeq import odeint


def euler_solver(f, h0, t_span, dt=0.01):
    """
    手写欧拉法求解器
    h(t+dt) = h(t) + f(h(t), t) * dt
    """
    t_values = np.arange(t_span[0], t_span[1], dt)
    h = h0.clone()
    trajectory = [h.clone()]
    for t in t_values[1:]:
        dh = f(h, t)
        h = h + dh * dt
        trajectory.append(h.clone())
    return torch.stack(trajectory)


def rk4_solver(f, h0, t_span, dt=0.01):
    """
    手写RK4求解器
    通过4次采样斜率加权平均, 精度O(dt^4)
    """
    t_values = np.arange(t_span[0], t_span[1], dt)
    h = h0.clone()
    trajectory = [h.clone()]
    for t in t_values[1:]:
        k1 = f(h, t)
        k2 = f(h + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(h + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(h + dt * k3, t + dt)
        h = h + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        trajectory.append(h.clone())
    return torch.stack(trajectory)


class ODEFunc(nn.Module):
    """
    Neural ODE的向量场函数: dh/dt = f(h, t)
    定义了隐藏状态在向量场中的"流动方向"
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 50),
            nn.Tanh(),
            nn.Linear(50, hidden_dim)
        )

    def forward(self, t, h):
        return self.net(h)


def demo_resnet_to_neural_ode():
    """演示: 从ResNet残差连接到Neural ODE的连续极限"""
    print("=" * 60)
    print("演示1: 从ResNet到Neural ODE —— '层'的消失")
    print("=" * 60)

    print("\nResNet残差连接: h_{t+1} = h_t + f(h_t, θ_t)")
    print("当层数->∞, 步长->0:")
    print("  h(t+Δt) = h(t) + f(h(t), t, θ) · Δt")
    print("  -> dh/dt = f(h(t), t, θ)  [Neural ODE]")

    dim = 2
    f = ODEFunc(dim)

    h0 = torch.tensor([[1.0, 0.0]])

    t_span_detailed = torch.linspace(0, 1, 100)
    trajectory = odeint(f, h0, t_span_detailed, method='dopri5')

    print(f"\n初始状态 h(0): {h0.numpy().flatten()}")
    print(f"最终状态 h(1): {trajectory[-1].detach().numpy().flatten()}")
    print("Neural ODE中, '层'的概念消失了, 取而代之的是积分时间T")


def demo_solvers_comparison():
    """演示: 不同ODE求解器的精度对比"""
    print("\n" + "=" * 60)
    print("演示2: Euler vs RK4 vs Dopri5 求解精度对比")
    print("=" * 60)

    def true_ode(h, t):
        return -0.5 * h + torch.sin(t)

    h0 = torch.tensor([2.0])
    t_end = 5.0
    dt = 0.1

    euler_traj = euler_solver(true_ode, h0, (0, t_end), dt=dt)
    rk4_traj = rk4_solver(true_ode, h0, (0, t_end), dt=dt)

    t_torch = torch.linspace(0, t_end, len(euler_traj))
    dopri_traj = odeint(lambda t, h: -0.5 * h + torch.sin(t), h0, t_torch, method='dopri5')

    t_vals = np.linspace(0, t_end, len(euler_traj))
    true_vals = np.array([2.0 * np.exp(-0.5 * t) +
                          (4.0 / 5.0) * np.sin(t) -
                          (2.0 / 5.0) * np.cos(t) +
                          (2.0 / 5.0) * np.exp(-0.5 * t)
                          for t in t_vals])

    euler_err = np.mean(np.abs(euler_traj.numpy().flatten() - true_vals))
    rk4_err = np.mean(np.abs(rk4_traj.numpy().flatten() - true_vals))
    dopri_err = np.mean(np.abs(dopri_traj.detach().numpy().flatten() - true_vals))

    print(f"\ndt = {dt}")
    print(f"  Euler  平均误差: {euler_err:.6f}  (一阶精度)")
    print(f"  RK4    平均误差: {rk4_err:.6f}  (四阶精度)")
    print(f"  Dopri5 平均误差: {dopri_err:.6f}  (自适应高精度)")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_vals, true_vals, 'k-', linewidth=2, label='解析解')
    ax.plot(t_vals, euler_traj.numpy().flatten(), 'r--', linewidth=1.5, label='Euler')
    ax.plot(t_vals, rk4_traj.numpy().flatten(), 'b-.', linewidth=1.5, label='RK4')
    ax.plot(t_vals, dopri_traj.detach().numpy().flatten(), 'g:', linewidth=2, label='Dopri5')
    ax.set_xlabel('时间 t')
    ax.set_ylabel('h(t)')
    ax.set_title('ODE求解器精度对比: dh/dt = -0.5h + sin(t)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('lnn_series/02_solvers_comparison.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/02_solvers_comparison.png")


def demo_vector_field():
    """演示: Neural ODE的向量场可视化"""
    print("\n" + "=" * 60)
    print("演示3: 向量场可视化 —— 隐藏状态的'流动'轨迹")
    print("=" * 60)

    def simple_ode(t, h):
        return torch.tensor([-0.5 * h[0] + 0.1 * h[1],
                             -0.1 * h[0] - 0.5 * h[1]])

    grid_x, grid_y = np.meshgrid(np.linspace(-2, 2, 15), np.linspace(-2, 2, 15))
    dx = -0.5 * grid_x + 0.1 * grid_y
    dy = -0.1 * grid_x - 0.5 * grid_y

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.quiver(grid_x, grid_y, dx, dy, alpha=0.5, color='gray')

    start_points = [[1.5, 1.5], [-1.5, 1.0], [0.5, -1.5], [-1.0, -1.0]]
    colors = ['red', 'blue', 'green', 'orange']

    for start, color in zip(start_points, colors):
        h0 = torch.tensor(start, dtype=torch.float32)
        t_span = torch.linspace(0, 10, 200)
        traj = odeint(simple_ode, h0, t_span, method='dopri5')
        traj_np = traj.detach().numpy()
        ax.plot(traj_np[:, 0], traj_np[:, 1], color=color, linewidth=2)
        ax.plot(start[0], start[1], 'o', color=color, markersize=8)

    ax.set_xlabel('h₁')
    ax.set_ylabel('h₂')
    ax.set_title('Neural ODE向量场: 状态从各起点流向平衡点')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig('lnn_series/02_vector_field.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/02_vector_field.png")
    print("  向量场 = 神经网络定义的'水流方向'")
    print("  隐藏状态 = 沿水流漂移的'纸船'")


def demo_neural_ode_training():
    """演示: 使用torchdiffeq训练Neural ODE"""
    print("\n" + "=" * 60)
    print("演示4: Neural ODE 训练实战 —— 学习正弦轨迹")
    print("=" * 60)

    torch.manual_seed(42)

    class SinODEFunc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(1, 16),
                nn.Tanh(),
                nn.Linear(16, 1)
            )

        def forward(self, t, h):
            return self.net(h)

    func = SinODEFunc()
    optimizer = torch.optim.Adam(func.parameters(), lr=0.01)

    t_train = torch.linspace(0, 2 * np.pi, 50)
    h0_train = torch.tensor([[0.0]])
    target = torch.sin(t_train).unsqueeze(1)

    print("\n训练Neural ODE学习 sin(t) 轨迹...")
    for epoch in range(300):
        optimizer.zero_grad()
        pred = odeint(func, h0_train, t_train, method='dopri5')
        loss = nn.MSELoss()(pred.squeeze(), target.squeeze())
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch + 1:3d}, Loss: {loss.item():.6f}")

    with torch.no_grad():
        pred_final = odeint(func, h0_train, t_train, method='dopri5')

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_train.numpy(), target.numpy().flatten(), 'b-', linewidth=2, label='目标 sin(t)')
    ax.plot(t_train.numpy(), pred_final.numpy().flatten(), 'r--', linewidth=2, label='Neural ODE预测')
    ax.set_xlabel('时间 t')
    ax.set_ylabel('h(t)')
    ax.set_title('Neural ODE 学习正弦轨迹')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('lnn_series/02_neural_ode_training.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/02_neural_ode_training.png")


if __name__ == "__main__":
    demo_resnet_to_neural_ode()
    demo_solvers_comparison()
    demo_vector_field()
    demo_neural_ode_training()

    print("\n" + "=" * 60)
    print("系列二总结:")
    print("  1. ResNet残差连接的连续极限 -> Neural ODE")
    print("  2. '层'的概念消失, 取而代之的是积分时间T")
    print("  3. 向量场f定义了状态的'流动方向'")
    print("  4. Euler快但粗糙, RK4均衡, Dopri5自适应高精度")
    print("  5. torchdiffeq: odeint()是Neural ODE的核心接口")
    print("=" * 60)
