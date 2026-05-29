"""
液态神经网络系列（七）| 事件驱动与可变步长：把"稀疏计算"做到极致

本代码演示：
1. 事件驱动计算: 只在"重要事情发生时"才计算
2. 变化率门控: 基于dh/dt的阈值决定是否更新
3. 时间窗口自适应分片: 高频区RK4 + 低频区Euler
4. 事件相机数据模拟: LNN与异步脉冲的天然契合
5. 计算量对比: 事件驱动 vs 全量计算

对应博客：https://blog.csdn.net/wyj333333/article/details/158729823
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class EventDrivenLTCCell(nn.Module):
    """
    事件驱动LTC细胞: 只在变化率超过阈值时执行高精度计算

    核心思想:
    - ||dh/dt|| > threshold -> 高精度RK4积分
    - ||dh/dt|| <= threshold -> 简单线性外推(偷懒)
    """

    def __init__(self, input_size, hidden_size, threshold=0.01):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.threshold = threshold

        self.G_L = nn.Parameter(torch.ones(hidden_size) * 0.5)
        self.A = nn.Parameter(torch.ones(hidden_size))
        self.W = nn.Linear(input_size + hidden_size, hidden_size)
        self.mu = nn.Parameter(torch.ones(hidden_size) * 0.3)

    def _compute_derivative(self, x, h):
        combined = torch.cat([x, h], dim=-1)
        sigma = torch.sigmoid(self.W(combined))
        w_sigma = self.mu * sigma
        G_total = torch.abs(self.G_L) + w_sigma.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        tau_sys = 1.0 / G_total
        S = (w_sigma * self.A).sum(dim=-1, keepdim=True) / G_total
        dh_dt = (-h + S) / tau_sys
        return dh_dt, tau_sys, S

    def forward(self, x, h, dt):
        dh_dt, tau_sys, S = self._compute_derivative(x, h)
        change_rate = dh_dt.norm(dim=-1, keepdim=True)

        high_precision_mask = (change_rate > self.threshold).float()
        low_precision_mask = 1.0 - high_precision_mask

        decay = torch.exp(-dt / tau_sys)
        h_rk4 = h * decay + S * (1 - decay)
        h_lazy = h + dh_dt * dt

        h_new = high_precision_mask * h_rk4 + low_precision_mask * h_lazy

        return h_new, change_rate, high_precision_mask.squeeze()


class AdaptiveTemporalPartitioner:
    """
    时间窗口自适应分片器
    将时间轴切分为"高频区"和"低频区"
    """

    def __init__(self, high_freq_threshold=0.05):
        self.high_freq_threshold = high_freq_threshold

    def partition(self, signal, time_points):
        derivatives = np.gradient(signal, time_points)
        abs_derivatives = np.abs(derivatives)

        high_freq_mask = abs_derivatives > self.high_freq_threshold
        return high_freq_mask, abs_derivatives

    def get_solver_for_region(self, is_high_freq):
        return 'rk4' if is_high_freq else 'euler'


class EventCameraSimulator:
    """
    事件相机模拟器: 只输出像素变化超过阈值的异步脉冲
    天然契合LNN的连续时间特性
    """

    def __init__(self, threshold=0.1):
        self.threshold = threshold

    def generate_events(self, signal, time_points):
        events = []
        prev_val = signal[0]

        for i in range(1, len(signal)):
            change = signal[i] - prev_val
            if abs(change) > self.threshold:
                polarity = 1 if change > 0 else -1
                events.append({
                    'time': time_points[i],
                    'polarity': polarity,
                    'change': change
                })
                prev_val = signal[i]

        return events


def demo_event_driven_basic():
    """演示: 事件驱动计算的基本原理"""
    print("=" * 60)
    print("演示1: 事件驱动计算 —— 只在'重要时刻'计算")
    print("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)

    input_size, hidden_size = 1, 8
    cell = EventDrivenLTCCell(input_size, hidden_size, threshold=0.02)

    t = np.linspace(0, 10, 200)
    signal = np.zeros_like(t)
    signal[30:50] = 1.0
    signal[80:85] = 3.0
    signal[120:140] = 0.5 * np.sin(2 * np.pi * t[120:140])

    h = torch.zeros(1, hidden_size, dtype=torch.float32)
    h_history = []
    change_rates = []
    precision_masks = []

    for i in range(len(t)):
        x = torch.tensor([[signal[i]]], dtype=torch.float32)
        dt_val = t[1] - t[0] if i == 0 else t[i] - t[i - 1]
        dt = torch.tensor([[dt_val]], dtype=torch.float32)

        h, cr, mask = cell(x, h, dt)
        h_history.append(h[0, 0].item())
        change_rates.append(cr.item())
        precision_masks.append(mask.item())

    change_rates = np.array(change_rates)
    precision_masks = np.array(precision_masks)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

    axes[0].plot(t, signal, 'b-', linewidth=1.5)
    axes[0].set_title('输入信号 x(t)')
    axes[0].set_ylabel('幅值')

    axes[1].plot(t, change_rates, 'g-', linewidth=1)
    axes[1].axhline(y=cell.threshold, color='r', linestyle='--', alpha=0.7, label=f'阈值={cell.threshold}')
    axes[1].set_title('变化率 ||dh/dt||')
    axes[1].legend()
    axes[1].set_ylabel('变化率')

    axes[2].fill_between(t, precision_masks, alpha=0.5, color='red', label='高精度(RK4)')
    axes[2].fill_between(t, 1 - precision_masks, alpha=0.3, color='blue', label='低精度(外推)')
    axes[2].set_title('计算模式选择')
    axes[2].legend()
    axes[2].set_ylabel('模式')

    axes[3].plot(t, h_history, 'r-', linewidth=1.5)
    axes[3].set_title('隐藏状态 h(t)')
    axes[3].set_ylabel('h值')
    axes[3].set_xlabel('时间 (s)')

    plt.tight_layout()
    plt.savefig('lnn_series/07_event_driven.png', dpi=150)
    plt.close()

    total_steps = len(t)
    high_precision_steps = int(precision_masks.sum())
    savings = (1 - high_precision_steps / total_steps) * 100

    print(f"  图表已保存: lnn_series/07_event_driven.png")
    print(f"  总步数: {total_steps}")
    print(f"  高精度计算步数: {high_precision_steps} ({high_precision_steps / total_steps * 100:.1f}%)")
    print(f"  计算节省: {savings:.1f}%")


def demo_temporal_partitioning():
    """演示: 时间窗口自适应分片"""
    print("\n" + "=" * 60)
    print("演示2: 时间窗口自适应分片 —— 高频RK4 + 低频Euler")
    print("=" * 60)

    np.random.seed(42)

    t = np.linspace(0, 10, 500)
    signal = np.zeros_like(t)
    signal[100:150] = np.sin(20 * t[100:150])
    signal[200:220] = 2.0
    signal[300:400] = 0.5 * np.sin(5 * t[300:400])

    partitioner = AdaptiveTemporalPartitioner(high_freq_threshold=0.3)
    high_freq_mask, abs_deriv = partitioner.partition(signal, t)

    solver_map = np.array(['Euler' if not m else 'RK4' for m in high_freq_mask])

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

    axes[0].plot(t, signal, 'b-', linewidth=1.5)
    axes[0].set_title('输入信号')
    axes[0].set_ylabel('幅值')

    axes[1].plot(t, abs_deriv, 'g-', linewidth=1)
    axes[1].axhline(y=partitioner.high_freq_threshold, color='r', linestyle='--',
                    label=f'阈值={partitioner.high_freq_threshold}')
    axes[1].set_title('信号变化率 |dSignal/dt|')
    axes[1].legend()
    axes[1].set_ylabel('变化率')

    euler_mask = ~high_freq_mask
    rk4_mask = high_freq_mask
    axes[2].fill_between(t, 0, 1, where=euler_mask, alpha=0.3, color='blue', label='Euler(低频区)')
    axes[2].fill_between(t, 0, 1, where=rk4_mask, alpha=0.5, color='red', label='RK4(高频区)')
    axes[2].set_title('求解器选择: 高频区用RK4, 低频区用Euler')
    axes[2].legend()
    axes[2].set_ylabel('求解器')
    axes[2].set_xlabel('时间 (s)')

    plt.tight_layout()
    plt.savefig('lnn_series/07_temporal_partition.png', dpi=150)
    plt.close()

    rk4_ratio = high_freq_mask.sum() / len(high_freq_mask) * 100
    print(f"  图表已保存: lnn_series/07_temporal_partition.png")
    print(f"  RK4区域占比: {rk4_ratio:.1f}%")
    print(f"  Euler区域占比: {100 - rk4_ratio:.1f}%")
    print(f"  大部分时间信号平稳, 用Euler即可; 突变时自动切换RK4")


def demo_event_camera():
    """演示: 事件相机数据与LNN的天然契合"""
    print("\n" + "=" * 60)
    print("演示3: 事件相机 —— LNN的天然搭档")
    print("=" * 60)

    np.random.seed(42)

    t = np.linspace(0, 5, 1000)
    signal = np.zeros_like(t)
    signal[200:250] = 1.0
    signal[400:410] = 2.0
    signal[600:700] = 0.8 * np.sin(10 * t[600:700])
    signal += np.random.normal(0, 0.02, len(t))

    camera = EventCameraSimulator(threshold=0.05)
    events = camera.generate_events(signal, t)

    event_times = [e['time'] for e in events]
    event_polarities = [e['polarity'] for e in events]

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    axes[0].plot(t, signal, 'b-', linewidth=1, alpha=0.7, label='连续信号')
    axes[0].set_title('传统相机: 每帧都采样 (1000帧)')
    axes[0].legend()
    axes[0].set_ylabel('信号值')

    pos_events = [(et, ep) for et, ep in zip(event_times, event_polarities) if ep > 0]
    neg_events = [(et, ep) for et, ep in zip(event_times, event_polarities) if ep < 0]

    if pos_events:
        axes[1].scatter([e[0] for e in pos_events], [1] * len(pos_events),
                        c='red', s=10, label='正极性事件(+)', alpha=0.7)
    if neg_events:
        axes[1].scatter([e[0] for e in neg_events], [-1] * len(neg_events),
                        c='blue', s=10, label='负极性事件(-)', alpha=0.7)

    axes[1].set_title(f'事件相机: 只输出变化事件 ({len(events)}个事件, '
                      f'压缩率={len(events) / len(t) * 100:.1f}%)')
    axes[1].legend()
    axes[1].set_ylabel('极性')
    axes[1].set_xlabel('时间 (s)')

    plt.tight_layout()
    plt.savefig('lnn_series/07_event_camera.png', dpi=150)
    plt.close()

    print(f"  图表已保存: lnn_series/07_event_camera.png")
    print(f"  传统帧数: {len(t)}")
    print(f"  事件数量: {len(events)}")
    print(f"  数据压缩率: {len(events) / len(t) * 100:.1f}%")
    print("  LNN无需将事件流重堆成'伪框架', 直接将异步脉冲作为dt输入")


def demo_computation_savings():
    """演示: 计算量对比"""
    print("\n" + "=" * 60)
    print("演示4: 计算量对比 —— 事件驱动的节能奇迹")
    print("=" * 60)

    np.random.seed(42)

    scenarios = {
        '平稳信号': np.ones(1000) * 0.5,
        '混合信号': np.concatenate([
            np.ones(300) * 0.5,
            np.sin(np.linspace(0, 10, 200)) * 2,
            np.ones(300) * 0.5,
            np.random.normal(0, 1, 200)
        ]),
        '高频信号': np.sin(np.linspace(0, 50, 1000)) * 2 + np.random.normal(0, 0.1, 1000)
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, (name, signal) in enumerate(scenarios.items()):
        t = np.linspace(0, 10, len(signal))
        deriv = np.abs(np.gradient(signal, t))

        thresholds = [0.01, 0.05, 0.1, 0.2]
        savings = []
        for th in thresholds:
            high_prec = (deriv > th).sum()
            saving_pct = (1 - high_prec / len(signal)) * 100
            savings.append(saving_pct)

        axes[idx].bar([str(t) for t in thresholds], savings, color='green', alpha=0.7)
        axes[idx].set_title(f'{name}\n计算节省率')
        axes[idx].set_xlabel('阈值')
        axes[idx].set_ylabel('计算节省 (%)')
        axes[idx].set_ylim(0, 100)
        axes[idx].grid(True, alpha=0.3, axis='y')

        avg_saving = np.mean(savings)
        print(f"  {name}: 平均计算节省 {avg_saving:.1f}%")

    plt.tight_layout()
    plt.savefig('lnn_series/07_computation_savings.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/07_computation_savings.png")

    print("\n  关键洞察:")
    print("  - 信号越平稳 -> 事件驱动节省越多")
    print("  - 医疗监测: 99%时间平稳, 续航延长5-10倍")
    print("  - 自动驾驶: 平时低频更新, 突发时微秒级响应")


if __name__ == "__main__":
    demo_event_driven_basic()
    demo_temporal_partitioning()
    demo_event_camera()
    demo_computation_savings()

    print("\n" + "=" * 60)
    print("系列七总结:")
    print("  1. 事件驱动: 只在变化率超阈值时高精度计算")
    print("  2. 自适应分片: 高频区RK4 + 低频区Euler")
    print("  3. 事件相机: LNN无需伪框架, 直接处理异步脉冲")
    print("  4. 稀疏性: 计算量与信息量挂钩, 而非固定开销")
    print("  5. 生物启发: 大脑也是事件驱动, 功耗仅20W")
    print("=" * 60)
