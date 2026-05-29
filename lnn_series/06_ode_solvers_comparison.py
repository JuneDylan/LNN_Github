"""
液态神经网络系列（六）| 数学求解器全景图：Euler、RK4、Dopri5、自适应步长怎么选？

本代码演示：
1. 手写Euler/RK4/Dopri5求解器并对比精度
2. 自适应步长机制: Dopri5如何智能调整步长
3. 刚性问题: 不同求解器的稳定性差异
4. "三步走"策略: 训练->工业->边缘的求解器选择
5. NFE(函数评估次数)分析

对应博客：https://blog.csdn.net/wyj333333/article/details/158729682
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchdiffeq import odeint


def euler_step(f, t, h, dt):
    return h + dt * f(t, h)


def rk4_step(f, t, h, dt):
    k1 = f(t, h)
    k2 = f(t + 0.5 * dt, h + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, h + 0.5 * dt * k2)
    k4 = f(t + dt, h + dt * k3)
    return h + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


class Dopri5Tracker(nn.Module):
    """
    Dopri5求解器 + NFE追踪器
    自适应步长: 同时计算4阶和5阶解, 用误差控制步长
    """

    def __init__(self, func):
        super().__init__()
        self.func = func
        self.nfe = 0

    def forward(self, t, h):
        self.nfe += 1
        return self.func(t, h)

    def reset_nfe(self):
        self.nfe = 0


def demo_euler_vs_rk4():
    """演示: Euler vs RK4 精度与步长关系"""
    print("=" * 60)
    print("演示1: Euler vs RK4 —— 步长与精度的博弈")
    print("=" * 60)

    def true_ode(t, h):
        return -h + torch.sin(t)

    h0 = torch.tensor([1.0])
    t_end = 5.0

    dt_values = [0.5, 0.1, 0.01]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, dt in enumerate(dt_values):
        t_vals = np.arange(0, t_end, dt)
        h_euler = h0.clone()
        h_rk4 = h0.clone()
        euler_traj = [h_euler.clone()]
        rk4_traj = [h_rk4.clone()]

        for i in range(len(t_vals) - 1):
            t = t_vals[i]
            h_euler = euler_step(true_ode, t, h_euler, dt)
            h_rk4 = rk4_step(true_ode, t, h_rk4, dt)
            euler_traj.append(h_euler.clone())
            rk4_traj.append(h_rk4.clone())

        euler_traj = torch.stack(euler_traj).numpy().flatten()
        rk4_traj = torch.stack(rk4_traj).numpy().flatten()

        t_fine = np.linspace(0, t_end, 500)
        true_vals = np.array([
            (1.0 + 0.5 * np.exp(-t_fine[i]) * (np.sin(t_fine[i]) - np.cos(t_fine[i]) + 2))
            for i in range(len(t_fine))
        ])

        axes[idx].plot(t_fine, true_vals, 'k-', linewidth=2, label='解析解')
        axes[idx].plot(t_vals, euler_traj, 'ro-', markersize=3, linewidth=1, label='Euler')
        axes[idx].plot(t_vals, rk4_traj, 'bs-', markersize=3, linewidth=1, label='RK4')
        axes[idx].set_title(f'dt = {dt}')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

        euler_err = np.mean(np.abs(euler_traj - np.interp(t_vals, t_fine, true_vals)))
        rk4_err = np.mean(np.abs(rk4_traj - np.interp(t_vals, t_fine, true_vals)))
        print(f"  dt={dt}: Euler误差={euler_err:.6f}, RK4误差={rk4_err:.6f}, "
              f"精度提升={euler_err / max(rk4_err, 1e-10):.0f}x")

    plt.tight_layout()
    plt.savefig('lnn_series/06_euler_vs_rk4.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/06_euler_vs_rk4.png")


def demo_adaptive_step_size():
    """演示: Dopri5自适应步长机制"""
    print("\n" + "=" * 60)
    print("演示2: Dopri5自适应步长 —— 智能导航员")
    print("=" * 60)

    class StiffODE(nn.Module):
        def forward(self, t, h):
            return -10.0 * h + 10.0 * torch.sin(t)

    func = StiffODE()
    h0 = torch.tensor([1.0])
    t_span = torch.linspace(0, 5, 100)

    nfe_tracker = Dopri5Tracker(func)
    nfe_tracker.reset_nfe()
    traj_dopri = odeint(nfe_tracker, h0, t_span, method='dopri5')
    nfe_dopri = nfe_tracker.nfe

    nfe_tracker.reset_nfe()
    traj_rk4 = odeint(nfe_tracker, h0, t_span, method='rk4')
    nfe_rk4 = nfe_tracker.nfe

    print(f"\n  Dopri5 NFE (函数评估次数): {nfe_dopri}")
    print(f"  RK4   NFE (函数评估次数): {nfe_rk4}")
    print("  Dopri5在变化剧烈的区域自动缩小步长(更多NFE)")
    print("  在平稳区域自动加大步长(更少NFE)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(t_span.numpy(), traj_dopri.numpy().flatten(), 'b-', linewidth=2, label='Dopri5')
    axes[0].plot(t_span.numpy(), traj_rk4.numpy().flatten(), 'r--', linewidth=1.5, label='RK4')
    axes[0].set_title('Dopri5 vs RK4: 刚性ODE求解')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlabel('时间 t')

    methods = ['Euler', 'RK4', 'Dopri5']
    nfes = [100, nfe_rk4, nfe_dopri]
    colors = ['red', 'blue', 'green']

    axes[1].bar(methods, nfes, color=colors, alpha=0.7)
    axes[1].set_title('NFE (函数评估次数) 对比')
    axes[1].set_ylabel('NFE')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('lnn_series/06_adaptive_step.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/06_adaptive_step.png")


def demo_stiff_problem():
    """演示: 刚性问题中不同求解器的表现"""
    print("\n" + "=" * 60)
    print("演示3: 刚性问题 —— 求解器的'极限测试'")
    print("=" * 60)

    class StiffODEFunc(nn.Module):
        def forward(self, t, h):
            return torch.tensor([-50.0 * h[0] + 50.0 * torch.cos(t)])

    h0 = torch.tensor([0.0])
    t_span = torch.linspace(0, 2, 200)

    results = {}
    for method in ['euler', 'rk4', 'dopri5']:
        try:
            if method == 'euler':
                traj = odeint(StiffODEFunc(), h0, t_span, method='euler',
                              options={'step_size': 0.001})
            elif method == 'rk4':
                traj = odeint(StiffODEFunc(), h0, t_span, method='rk4',
                              options={'step_size': 0.01})
            else:
                traj = odeint(StiffODEFunc(), h0, t_span, method='dopri5')

            results[method] = traj.detach().numpy().flatten()
            is_stable = not (np.isnan(results[method]).any() or np.isinf(results[method]).any())
            max_val = np.abs(results[method]).max()
            print(f"  {method:8s}: 稳定={is_stable}, 最大值={max_val:.4f}")
        except Exception as e:
            print(f"  {method:8s}: 求解失败 - {e}")

    fig, ax = plt.subplots(figsize=(10, 5))
    for method, traj in results.items():
        ax.plot(t_span.numpy(), traj, linewidth=1.5, label=method)

    ax.set_title('刚性ODE: dh/dt = -50h + 50cos(t)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('时间 t')
    plt.tight_layout()
    plt.savefig('lnn_series/06_stiff_problem.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/06_stiff_problem.png")


def demo_three_step_strategy():
    """演示: 三步走策略"""
    print("\n" + "=" * 60)
    print("演示4: '三步走'策略 —— 从实验室到产品")
    print("=" * 60)

    print("""
    +---------------------------------------------------------+
    |  第一步: 训练阶段 —— 首选 Dopri5                        |
    |  -------------------------------------                   |
    |  - 目标: 确保收敛, 不在乎速度                             |
    |  - method='dopri5', rtol=1e-5, atol=1e-5               |
    |  - 配合 odeint_adjoint 实现O(1)内存训练                  |
    +---------------------------------------------------------+
    |  第二步: 工业落地 —— 切换至 RK4                          |
    |  -------------------------------------                   |
    |  - 目标: 计算耗时可控, 适合实时系统                        |
    |  - method='rk4', 固定步长                                |
    |  - 根据数据平均采样频率选择步长                            |
    +---------------------------------------------------------+
    |  第三步: 边缘部署 —— 极限压缩 Euler                       |
    |  -------------------------------------                   |
    |  - 目标: 最小计算量, 适合MCU                              |
    |  - method='euler', 单步计算                               |
    |  - 建议使用量化感知训练(QAT)弥补精度损失                   |
    +---------------------------------------------------------+
    """)

    print("  求解器全景对比:")
    print(f"  {'特性':<16} | {'Euler':<12} | {'RK4':<12} | {'Dopri5':<12}")
    print(f"  {'-' * 16} | {'-' * 12} | {'-' * 12} | {'-' * 12}")
    print(f"  {'计算复杂度':<16} | {'极低':<12} | {'中等':<12} | {'高(动态)':<12}")
    print(f"  {'数值稳定性':<16} | {'差':<12} | {'好':<12} | {'极佳':<12}")
    print(f"  {'内存占用':<16} | {'最小':<12} | {'中等':<12} | {'较大':<12}")
    print(f"  {'训练速度':<16} | {'最快':<12} | {'稳定':<12} | {'波动':<12}")
    print(f"  {'典型应用':<16} | {'MCU/边缘':<12} | {'工业部署':<12} | {'科研训练':<12}")


def demo_nfe_analysis():
    """演示: NFE分析 —— 不同求解器的计算效率"""
    print("\n" + "=" * 60)
    print("演示5: NFE (函数评估次数) 分析")
    print("=" * 60)

    class SimpleLTC(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, 16),
                nn.Tanh(),
                nn.Linear(16, dim)
            )

        def forward(self, t, h):
            return -0.5 * h + 0.1 * self.net(h)

    dim = 4
    h0 = torch.randn(1, dim)
    t_span = torch.linspace(0, 5, 50)

    for method in ['euler', 'rk4', 'dopri5']:
        tracker = Dopri5Tracker(SimpleLTC(dim))
        tracker.reset_nfe()
        try:
            if method == 'euler':
                traj = odeint(tracker, h0, t_span, method='euler',
                              options={'step_size': 0.05})
            elif method == 'rk4':
                traj = odeint(tracker, h0, t_span, method='rk4',
                              options={'step_size': 0.1})
            else:
                traj = odeint(tracker, h0, t_span, method='dopri5')

            print(f"  {method:8s}: NFE={tracker.nfe:5d}, "
                  f"输出范数={traj[-1].norm():.4f}")
        except Exception as e:
            print(f"  {method:8s}: 失败 - {e}")

    print("\n  NFE越少 -> 计算越快, 但可能精度越低")
    print("  Dopri5的NFE是动态的, 取决于ODE的复杂度")


if __name__ == "__main__":
    demo_euler_vs_rk4()
    demo_adaptive_step_size()
    demo_stiff_problem()
    demo_three_step_strategy()
    demo_nfe_analysis()

    print("\n" + "=" * 60)
    print("系列六总结:")
    print("  1. Euler: 最快但最粗糙, 适合MCU边缘部署")
    print("  2. RK4: 精度与速度的黄金平衡, 适合工业部署")
    print("  3. Dopri5: 自适应步长, 训练首选")
    print("  4. 三步走: 训练Dopri5 -> 工业RK4 -> 边缘Euler")
    print("  5. NFE: 衡量求解器计算效率的关键指标")
    print("=" * 60)
