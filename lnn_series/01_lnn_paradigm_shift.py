"""
液态神经网络系列（一）| 液态神经网络是什么？——从"脉冲"到"连续"的范式转移

本代码演示：
1. 传统离散RNN vs 液态神经网络(LNN)的核心差异
2. MiniLiquidCell：LNN核心思想的极简实现
3. 非均匀采样场景下LNN的鲁棒性优势
4. 使用ncps库快速体验CfC/LTC模型

对应博客：https://blog.csdn.net/wyj333333/article/details/156560664
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class MiniLiquidCell(nn.Module):
    """
    极简液态神经元：展示LNN核心思想
    dh/dt = -h/tau + drive
    离散化: h_new = h_prev * exp(-dt/tau) + drive * (1 - exp(-dt/tau))
    关键: dt(时间差)直接参与计算, 而非仅作为下标索引
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.f_x = nn.Linear(input_size, hidden_size)
        self.tau_x = nn.Linear(input_size, hidden_size)

    def forward(self, x, h_prev, dt):
        drive = torch.tanh(self.f_x(x))
        tau = torch.sigmoid(self.tau_x(x)) + 0.01
        decay = torch.exp(-dt / tau)
        h_now = h_prev * decay + drive * (1 - decay)
        return h_now


class TraditionalRNNCell(nn.Module):
    """
    传统离散RNN: h_t = tanh(W_x * x_t + W_h * h_{t-1} + b)
    时间t仅是下标索引, 不参与计算
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W_x = nn.Linear(input_size, hidden_size)
        self.W_h = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, h_prev):
        return torch.tanh(self.W_x(x) + self.W_h(h_prev))


def demo_paradigm_shift():
    """演示: 离散模型 vs 连续模型对时间的理解"""
    print("=" * 60)
    print("演示1: 范式转移 —— 时间从'下标'到'自变量'")
    print("=" * 60)

    input_size, hidden_size = 4, 8
    lnn_cell = MiniLiquidCell(input_size, hidden_size)
    rnn_cell = TraditionalRNNCell(input_size, hidden_size)

    x = torch.randn(1, input_size)
    h_lnn = torch.zeros(1, hidden_size)
    h_rnn = torch.zeros(1, hidden_size)

    print("\n传统RNN: 不管dt是0.1s还是10s, 输出完全一样")
    h_rnn_1 = rnn_cell(x, h_rnn)
    h_rnn_2 = rnn_cell(x, h_rnn)
    print(f"  dt=0.1s输出范数: {h_rnn_1.norm():.4f}")
    print(f"  dt=10.0s输出范数: {h_rnn_2.norm():.4f}")
    print(f"  两者是否相同: {torch.allclose(h_rnn_1, h_rnn_2)}")

    print("\n液态LNN: dt不同, 输出截然不同 —— 时间是真正的物理量")
    dt_short = torch.tensor([[0.1]])
    dt_long = torch.tensor([[10.0]])
    h_lnn_short = lnn_cell(x, h_lnn, dt_short)
    h_lnn_long = lnn_cell(x, h_lnn, dt_long)
    print(f"  dt=0.1s输出范数: {h_lnn_short.norm():.4f}")
    print(f"  dt=10.0s输出范数: {h_lnn_long.norm():.4f}")
    print(f"  两者是否相同: {torch.allclose(h_lnn_short, h_lnn_long)}")


def demo_robustness_to_irregular_sampling():
    """演示: LNN对非均匀采样的天然鲁棒性"""
    print("\n" + "=" * 60)
    print("演示2: 非均匀采样下的鲁棒性对比")
    print("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)

    input_size, hidden_size, output_size = 1, 16, 1
    seq_len = 50

    t_uniform = np.linspace(0, 5, seq_len)
    t_irregular = np.sort(np.random.uniform(0, 5, seq_len))

    signal_uniform = np.sin(2 * np.pi * t_uniform)
    signal_irregular = np.sin(2 * np.pi * t_irregular)

    lnn_cell = MiniLiquidCell(input_size, hidden_size)
    fc = nn.Linear(hidden_size, output_size)

    def run_lnn(signal, time_points):
        h = torch.zeros(1, hidden_size, dtype=torch.float32)
        outputs = []
        for i in range(len(signal)):
            x = torch.tensor([[signal[i]]], dtype=torch.float32)
            if i == 0:
                dt = torch.tensor([[time_points[1] - time_points[0]]], dtype=torch.float32)
            else:
                dt = torch.tensor([[time_points[i] - time_points[i - 1]]], dtype=torch.float32)
            dt = torch.clamp(dt, min=1e-4)
            h = lnn_cell(x, h, dt)
            outputs.append(fc(h).detach().numpy().flatten()[0])
        return np.array(outputs)

    out_uniform = run_lnn(signal_uniform, t_uniform)
    out_irregular = run_lnn(signal_irregular, t_irregular)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))

    axes[0].scatter(t_uniform, signal_uniform, c='blue', s=20, label='均匀采样点')
    axes[0].plot(t_uniform, out_uniform, 'r-', linewidth=1.5, label='LNN输出(均匀)')
    axes[0].set_title('均匀采样 (dt恒定)')
    axes[0].legend()
    axes[0].set_xlabel('时间 (s)')

    axes[1].scatter(t_irregular, signal_irregular, c='green', s=20, label='非均匀采样点')
    axes[1].plot(t_irregular, out_irregular, 'r-', linewidth=1.5, label='LNN输出(非均匀)')
    axes[1].set_title('非均匀采样 (dt随机)')
    axes[1].legend()
    axes[1].set_xlabel('时间 (s)')

    plt.tight_layout()
    plt.savefig('lnn_series/01_irregular_sampling.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/01_irregular_sampling.png")
    print(f"  均匀采样输出标准差: {out_uniform.std():.4f}")
    print(f"  非均匀采样输出标准差: {out_irregular.std():.4f}")
    print("  LNN通过dt感知时间间隔, 对非均匀采样具有天然适应性")


def demo_dynamic_tau():
    """演示: 液态时间常数tau的动态变化"""
    print("\n" + "=" * 60)
    print("演示3: '液态'本质 —— 动态时间常数tau")
    print("=" * 60)

    torch.manual_seed(42)
    input_size, hidden_size = 1, 1
    cell = MiniLiquidCell(input_size, hidden_size)

    t = np.linspace(0, 10, 200)
    signal = np.zeros_like(t)
    signal[50:70] = 1.0
    signal[120:125] = 5.0
    signal[160:] = 0.5 * np.sin(2 * np.pi * t[160:])

    h = torch.zeros(1, hidden_size)
    h_history = []
    tau_history = []

    for i in range(len(t)):
        x = torch.tensor([[signal[i]]], dtype=torch.float32)
        dt_val = t[1] - t[0] if i == 0 else t[i] - t[i - 1]
        dt = torch.tensor([[dt_val]])

        tau_val = torch.sigmoid(cell.tau_x(x)).detach().numpy().flatten()[0] + 0.01
        tau_history.append(tau_val)

        h = cell(x, h, dt)
        h_history.append(h.detach().numpy().flatten()[0])

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(t, signal, 'b-', linewidth=1.5)
    axes[0].set_title('输入信号 x(t)')
    axes[0].set_ylabel('幅值')

    axes[1].plot(t, tau_history, 'g-', linewidth=1.5)
    axes[1].set_title('动态时间常数 τ(t) —— 由输入决定')
    axes[1].set_ylabel('τ值')

    axes[2].plot(t, h_history, 'r-', linewidth=1.5)
    axes[2].set_title('隐藏状态 h(t) —— 液态响应')
    axes[2].set_ylabel('h值')
    axes[2].set_xlabel('时间 (s)')

    plt.tight_layout()
    plt.savefig('lnn_series/01_dynamic_tau.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/01_dynamic_tau.png")
    print("  信号剧烈变化时 -> tau变小 -> 快速响应(轻灵)")
    print("  信号平稳时 -> tau变大 -> 保留记忆(黏稠)")


def demo_ncps_quickstart():
    """使用ncps库快速体验LNN"""
    print("\n" + "=" * 60)
    print("演示4: ncps库快速体验 —— CfC与LTC模型")
    print("=" * 60)

    try:
        from ncps.torch import CfC, LTC
        from ncps.wirings import AutoNCP

        input_size = 20
        units = 28

        print("\n1. 全连接CfC模型:")
        cfc_fc = CfC(input_size, units)
        x = torch.randn(2, 3, input_size)
        h0 = torch.zeros(2, units)
        output, hn = cfc_fc(x, h0)
        print(f"   输入形状: {x.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   最终隐藏状态形状: {hn.shape}")

        print("\n2. 全连接LTC模型:")
        ltc_fc = LTC(input_size, units)
        output_ltc, hn_ltc = ltc_fc(x, h0)
        print(f"   输出形状: {output_ltc.shape}")

        print("\n3. AutoNCP接线 + CfC (稀疏结构化连接):")
        wiring = AutoNCP(units=28, output_size=4)
        cfc_ncp = CfC(input_size, wiring)
        output_ncp, hn_ncp = cfc_ncp(x, h0)
        print(f"   输出形状: {output_ncp.shape}")
        print(f"   NCP接线图: 28个神经元, 4个输出")

        print("\n4. AutoNCP接线 + LTC:")
        ltc_ncp = LTC(input_size, wiring)
        output_ltc_ncp, hn_ltc_ncp = ltc_ncp(x, h0)
        print(f"   输出形状: {output_ltc_ncp.shape}")

        print("\nncps库核心组件:")
        print("  - CfC: 闭式连续时间网络, 无需ODE求解器, 速度快")
        print("  - LTC: 液态时间常数网络, 基于ODE求解, 精度高")
        print("  - AutoNCP: 自动生成C.elegans风格的稀疏连接")

    except ImportError:
        print("  ncps库未安装, 请运行: pip install ncps")
        print("  跳过ncps演示")


if __name__ == "__main__":
    demo_paradigm_shift()
    demo_robustness_to_irregular_sampling()
    demo_dynamic_tau()
    demo_ncps_quickstart()

    print("\n" + "=" * 60)
    print("系列一总结:")
    print("  1. 传统RNN: 时间仅是下标, dt不影响计算")
    print("  2. LNN: 时间是物理量, dt直接参与状态演化")
    print("  3. 动态tau: 信号剧烈时快速响应, 平稳时保留记忆")
    print("  4. ncps库: 提供CfC/LTC + AutoNCP接线, 开箱即用")
    print("=" * 60)
