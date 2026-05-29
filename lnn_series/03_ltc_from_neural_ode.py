"""
液态神经网络系列（三）| 从 Neural ODE 到 LTC：给神经网络注入物理灵魂

本代码演示：
1. Neural ODE的"自由"问题：缺乏物理约束导致不稳定
2. LTC核心方程：漏电项 + 突触输入项
3. LTC的自限制机制：(A - h(t)) 确保状态有界
4. 动态时间常数tau_sys的物理直觉
5. 使用ncps库的LTC模型

对应博客：https://blog.csdn.net/wyj333333/article/details/156643920
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchdiffeq import odeint


class NeuralODEFunc(nn.Module):
    """标准Neural ODE: dh/dt = f(h, t, θ) —— 无约束的向量场"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, hidden_dim)
        )

    def forward(self, t, h):
        return self.net(h)


class LTCFunc(nn.Module):
    """
    LTC (Liquid Time-constant) 动力学:
    dh/dt = -G_L * h(t) + Σ (A_i - h(t)) * w_i * σ_i(x(t), h(t))

    核心物理约束:
    1. 漏电项 -G_L*h(t): 无输入时状态自动回归静息电位
    2. 自限制 (A_i - h(t)): 状态接近目标时推动力自动减小
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.G_L = nn.Parameter(torch.ones(hidden_dim) * 0.5)
        self.A = nn.Parameter(torch.ones(hidden_dim))
        self.W = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.input_dim = input_dim

    def forward(self, t, h):
        x_t = self._get_input_at(t)
        combined = torch.cat([x_t, h], dim=-1)
        sigma = torch.sigmoid(self.W(combined))
        leakage = -torch.abs(self.G_L) * h
        synaptic = (self.A - h) * sigma
        return leakage + synaptic

    def _get_input_at(self, t):
        return torch.zeros(1, self.input_dim)


class LTCCellSimple(nn.Module):
    """
    简化LTC细胞 —— 用于理解核心物理机制
    dh/dt = -(G_L + Σ w_i*σ_i) * h + Σ w_i*σ_i*A_i
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.G_L = nn.Parameter(torch.tensor(0.5))
        self.A = nn.Parameter(torch.ones(hidden_size))
        self.W_syn = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x, h, dt):
        combined = torch.cat([x, h], dim=-1)
        sigma = torch.sigmoid(self.W_syn(combined))

        G_total = torch.abs(self.G_L) + sigma.sum(dim=-1, keepdim=True) * 0.1
        drive = (sigma * self.A).sum(dim=-1, keepdim=True) * 0.1

        tau_sys = 1.0 / (G_total + 1e-6)
        decay = torch.exp(-dt / tau_sys)
        h_new = h * decay + drive * tau_sys * (1 - decay)
        return h_new


def demo_stability_comparison():
    """演示: Neural ODE vs LTC 的稳定性对比"""
    print("=" * 60)
    print("演示1: Neural ODE vs LTC —— 物理约束的力量")
    print("=" * 60)

    torch.manual_seed(42)
    dim = 2

    neural_ode = NeuralODEFunc(dim)
    ltc_func = LTCFunc(1, dim)

    h0 = torch.tensor([[2.0, -1.5]])
    t_span = torch.linspace(0, 10, 200)

    try:
        ode_traj = odeint(neural_ode, h0, t_span, method='dopri5',
                          options={'max_num_steps': 5000})
        ode_max = ode_traj.abs().max().item()
        print(f"\nNeural ODE 状态最大绝对值: {ode_max:.4f}")
        ode_stable = not (torch.isnan(ode_traj).any() or torch.isinf(ode_traj).any())
        print(f"Neural ODE 是否稳定: {ode_stable}")
    except Exception as e:
        print(f"\nNeural ODE 求解失败: {e}")
        ode_traj = None

    ltc_traj = odeint(ltc_func, h0, t_span, method='dopri5')
    ltc_max = ltc_traj.abs().max().item()
    print(f"\nLTC 状态最大绝对值: {ltc_max:.4f}")
    print(f"LTC 是否稳定: {not (torch.isnan(ltc_traj).any() or torch.isinf(ltc_traj).any())}")

    print("\n关键差异:")
    print("  Neural ODE: f(h,t)无约束, 状态可能爆炸")
    print("  LTC: (A-h)自限制机制 + 漏电项, 状态始终有界")


def demo_self_limiting_mechanism():
    """演示: LTC的自限制机制 (A - h) 如何防止状态爆炸"""
    print("\n" + "=" * 60)
    print("演示2: 自限制机制 (A - h) —— 状态的'天花板'")
    print("=" * 60)

    A_val = 1.0
    G_L = 0.5
    h_values = np.linspace(-2, 4, 200)

    force_unconstrained = np.ones_like(h_values) * 0.5
    force_self_limited = (A_val - h_values) * 0.5
    leakage = -G_L * h_values
    total_ltc = leakage + force_self_limited

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(h_values, force_unconstrained, 'r-', linewidth=2, label='无约束驱动力 (常数)')
    axes[0].plot(h_values, force_self_limited, 'b-', linewidth=2, label='LTC驱动力 (A-h)·σ')
    axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[0].axvline(x=A_val, color='green', linestyle=':', alpha=0.7, label=f'A={A_val} (平衡电位)')
    axes[0].set_xlabel('h(t)')
    axes[0].set_ylabel('驱动力')
    axes[0].set_title('驱动力对比: 无约束 vs 自限制')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(h_values, total_ltc, 'b-', linewidth=2, label='LTC总dh/dt')
    axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1].axvline(x=A_val, color='green', linestyle=':', alpha=0.7, label=f'h=A={A_val}')
    axes[1].fill_between(h_values, total_ltc, 0, where=(total_ltc > 0), alpha=0.2, color='red', label='h增大区')
    axes[1].fill_between(h_values, total_ltc, 0, where=(total_ltc < 0), alpha=0.2, color='blue', label='h减小区')
    axes[1].set_xlabel('h(t)')
    axes[1].set_ylabel('dh/dt')
    axes[1].set_title('LTC总动力学: 状态始终被拉回平衡点')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lnn_series/03_self_limiting.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/03_self_limiting.png")
    print("  当h < A: 驱动力为正, h被推向A")
    print("  当h > A: 驱动力为负, h被拉回A")
    print("  -> 状态永远被限制在物理合理的范围内")


def demo_dynamic_time_constant():
    """演示: LTC动态时间常数tau_sys的物理直觉"""
    print("\n" + "=" * 60)
    print("演示3: 动态时间常数 τ_sys —— '液态'的黏度")
    print("=" * 60)

    torch.manual_seed(42)
    hidden_dim = 1
    input_dim = 1

    ltc = LTCFunc(input_dim, hidden_dim)

    input_levels = [0.0, 0.5, 1.0, 2.0, 5.0]
    h0 = torch.zeros(1, hidden_dim)
    t_span = torch.linspace(0, 5, 100)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for level in input_levels:
        ltc._cached_input = torch.tensor([[level]])

        original_get_input = ltc._get_input_at

        def make_input_fn(lvl):
            def _get_input_at(self, t):
                return torch.tensor([[lvl]])
            return _get_input_at

        import types
        ltc._get_input_at = types.MethodType(make_input_fn(level), ltc)

        traj = odeint(ltc, h0, t_span, method='dopri5')

        combined = torch.cat([torch.tensor([[level]]), h0], dim=-1)
        sigma = torch.sigmoid(ltc.W(combined))
        G_total = torch.abs(ltc.G_L) + sigma.sum() * 0.1
        tau_sys = 1.0 / G_total.item()

        axes[0].plot(t_span.numpy(), traj.detach().numpy().flatten(),
                     linewidth=2, label=f'输入={level}, τ_sys={tau_sys:.3f}')

    axes[0].set_xlabel('时间 t')
    axes[0].set_ylabel('h(t)')
    axes[0].set_title('不同输入强度下的LTC响应')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    input_range = np.linspace(0, 5, 100)
    tau_values = []
    for inp in input_range:
        combined = torch.cat([torch.tensor([[inp]]), torch.zeros(1, hidden_dim)], dim=-1)
        sigma = torch.sigmoid(ltc.W(combined))
        G_total = torch.abs(ltc.G_L) + sigma.sum() * 0.1
        tau_values.append(1.0 / G_total.item())

    axes[1].plot(input_range, tau_values, 'r-', linewidth=2)
    axes[1].set_xlabel('输入强度')
    axes[1].set_ylabel('τ_sys (系统时间常数)')
    axes[1].set_title('动态时间常数: 输入越强, 响应越快')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lnn_series/03_dynamic_tau.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/03_dynamic_tau.png")
    print("  输入剧烈 -> σ大 -> G_total大 -> τ_sys小 -> 快速响应(轻灵)")
    print("  输入平稳 -> σ小 -> G_total小 -> τ_sys大 -> 保留记忆(黏稠)")


def demo_ncps_ltc():
    """使用ncps库的LTC模型"""
    print("\n" + "=" * 60)
    print("演示4: ncps库 —— LTC模型实战")
    print("=" * 60)

    try:
        from ncps.torch import LTC
        from ncps.wirings import AutoNCP

        input_size = 8
        wiring = AutoNCP(16, 4)
        ltc = LTC(input_size, wiring)

        x = torch.randn(2, 10, input_size)
        h0 = torch.zeros(2, 16)

        output, hn = ltc(x, h0)
        print(f"\n输入形状: {x.shape}")
        print(f"输出形状: {output.shape}")
        print(f"最终隐藏状态: {hn.shape}")
        print(f"模型参数量: {sum(p.numel() for p in ltc.parameters())}")

        print("\nLTC核心参数含义:")
        print("  G_L (漏电导): 控制状态回归静息电位的速度")
        print("  A (平衡电位): 每个突触输入的'目标水位'")
        print("  W (突触权重): 输入信号的'电导率'")
        print("  τ_sys (动态时间常数): 由输入决定, 实现'液态'自适应")

    except ImportError:
        print("  ncps库未安装, 请运行: pip install ncps")


if __name__ == "__main__":
    demo_stability_comparison()
    demo_self_limiting_mechanism()
    demo_dynamic_time_constant()
    demo_ncps_ltc()

    print("\n" + "=" * 60)
    print("系列三总结:")
    print("  1. Neural ODE过于'自由', 缺乏物理约束导致不稳定")
    print("  2. LTC注入生物物理灵魂: 漏电项 + 自限制(A-h)")
    print("  3. (A-h)机制: 状态接近目标时推动力自动减小")
    print("  4. 动态τ_sys: 输入剧烈时快速响应, 平稳时保留记忆")
    print("  5. ncps.torch.LTC: 开箱即用的LTC实现")
    print("=" * 60)
