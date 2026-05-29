"""
液态神经网络系列（四）| 一条 PyTorch 从零搭建 LTC 细胞

本代码演示：
1. LTC微分方程的三大模块拆解: 输入电导/系统时间常数/数值积分器
2. 从零实现LTCCell类: 物理参数初始化 + 突触参数 + 前向演化
3. 封装LTCModel处理不规则时间序列
4. 正弦波抗干扰实验: 验证LTC的鲁棒性

对应博客：https://blog.csdn.net/wyj333333/article/details/157359416
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class LTCCell(nn.Module):
    """
    从零搭建的LTC细胞

    核心微分方程:
    dh/dt = -(G_L + Σ w_i*σ_i) * h + Σ w_i*σ_i * A_i

    拆解为三大模块:
    1. 输入电导: σ_i = sigmoid(W_σ * [x, h] + b_σ)  —— 突触激活
    2. 系统时间常数: τ_sys = 1 / (G_L + Σ w_i*σ_i)   —— 动态响应速度
    3. 数值积分器: h(t+dt) = h(t)*exp(-dt/τ) + S*τ*(1-exp(-dt/τ))

    其中 S = (Σ w_i*σ_i*A_i) / (G_L + Σ w_i*σ_i) 是系统的稳态
    """

    def __init__(self, input_size, hidden_size, ode_solver="euler", num_steps=1):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.ode_solver = ode_solver
        self.num_steps = num_steps

        self.G_L = nn.Parameter(torch.rand(hidden_size) * 0.5 + 0.1)
        self.A = nn.Parameter(torch.rand(hidden_size) * 2 - 1)

        self.W_sigma = nn.Linear(input_size + hidden_size, hidden_size)
        self.mu = nn.Parameter(torch.rand(hidden_size) * 0.5 + 0.1)

        nn.init.xavier_uniform_(self.W_sigma.weight)
        nn.init.zeros_(self.W_sigma.bias)

    def _compute_conductance(self, x, h):
        combined = torch.cat([x, h], dim=-1)
        sigma = torch.sigmoid(self.W_sigma(combined))
        return sigma

    def _compute_dynamics(self, x, h):
        sigma = self._compute_conductance(x, h)
        w_sigma = self.mu * sigma
        G_total = torch.abs(self.G_L) + w_sigma.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        tau_sys = 1.0 / G_total
        S = (w_sigma * self.A).sum(dim=-1, keepdim=True) / G_total
        return tau_sys, S

    def forward(self, x, h, dt=None):
        if dt is None:
            dt = torch.ones(x.size(0), 1, device=x.device)

        if self.ode_solver == "euler":
            return self._euler_step(x, h, dt)
        elif self.ode_solver == "rk4":
            return self._rk4_step(x, h, dt)
        elif self.ode_solver == "semi_implicit":
            return self._semi_implicit_step(x, h, dt)
        else:
            raise ValueError(f"Unknown solver: {self.ode_solver}")

    def _euler_step(self, x, h, dt):
        sub_dt = dt / self.num_steps
        for _ in range(self.num_steps):
            tau_sys, S = self._compute_dynamics(x, h)
            dh = (-h + S) / tau_sys
            h = h + dh * sub_dt
        return h

    def _rk4_step(self, x, h, dt):
        sub_dt = dt / self.num_steps
        for _ in range(self.num_steps):
            tau1, S1 = self._compute_dynamics(x, h)
            k1 = (-h + S1) / tau1

            h2 = h + 0.5 * sub_dt * k1
            tau2, S2 = self._compute_dynamics(x, h2)
            k2 = (-h2 + S2) / tau2

            h3 = h + 0.5 * sub_dt * k2
            tau3, S3 = self._compute_dynamics(x, h3)
            k3 = (-h3 + S3) / tau3

            h4 = h + sub_dt * k3
            tau4, S4 = self._compute_dynamics(x, h4)
            k4 = (-h4 + S4) / tau4

            h = h + (sub_dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return h

    def _semi_implicit_step(self, x, h, dt):
        sub_dt = dt / self.num_steps
        for _ in range(self.num_steps):
            tau_sys, S = self._compute_dynamics(x, h)
            decay = torch.exp(-sub_dt / tau_sys)
            h = h * decay + S * (1 - decay)
        return h


class LTCModel(nn.Module):
    """
    完整的LTC模型: LTCCell + 输出层
    支持不规则时间序列输入
    """

    def __init__(self, input_size, hidden_size, output_size,
                 ode_solver="semi_implicit", num_steps=4):
        super().__init__()
        self.ltc_cell = LTCCell(input_size, hidden_size, ode_solver, num_steps)
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x_seq, dt_seq=None, h0=None):
        batch_size, seq_len, _ = x_seq.shape
        if h0 is None:
            h = torch.zeros(batch_size, self.ltc_cell.hidden_size, device=x_seq.device)
        else:
            h = h0

        outputs = []
        for t in range(seq_len):
            x_t = x_seq[:, t, :]
            dt_t = dt_seq[:, t:t + 1] if dt_seq is not None else None
            h = self.ltc_cell(x_t, h, dt_t)
            outputs.append(self.output_layer(h))

        return torch.stack(outputs, dim=1), h


def demo_ltc_cell_basics():
    """演示: LTCCell的基本使用"""
    print("=" * 60)
    print("演示1: LTCCell 基本使用 —— 三大求解器对比")
    print("=" * 60)

    input_size, hidden_size = 4, 8
    x = torch.randn(2, input_size)
    h = torch.zeros(2, hidden_size)
    dt = torch.ones(2, 1) * 0.1

    for solver in ["euler", "rk4", "semi_implicit"]:
        cell = LTCCell(input_size, hidden_size, ode_solver=solver, num_steps=4)
        h_new = cell(x, h, dt)
        print(f"\n  {solver:16s}: h_new范数 = {h_new.norm():.4f}, "
              f"参数量 = {sum(p.numel() for p in cell.parameters())}")

    print("\n  semi_implicit (半隐式) 是最推荐的选择:")
    print("  利用LTC方程的解析结构, 精确且稳定")


def demo_sine_wave_robustness():
    """演示: 正弦波抗干扰实验"""
    print("\n" + "=" * 60)
    print("演示2: 正弦波抗干扰实验 —— LTC vs LSTM")
    print("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)

    input_size, hidden_size, output_size = 1, 16, 1
    seq_len = 100
    batch_size = 32

    t = np.linspace(0, 4 * np.pi, seq_len)
    signal_clean = np.sin(t)
    noise = np.random.normal(0, 0.3, (batch_size, seq_len, 1))
    signal_noisy = signal_clean.reshape(1, seq_len, 1) + noise
    target = signal_clean.reshape(1, seq_len, 1).repeat(batch_size, axis=0)

    x_train = torch.tensor(signal_noisy, dtype=torch.float32)
    y_train = torch.tensor(target, dtype=torch.float32)

    ltc_model = LTCModel(input_size, hidden_size, output_size,
                         ode_solver="semi_implicit", num_steps=4)
    lstm_model = nn.Sequential(
        nn.LSTM(input_size, hidden_size, batch_first=True),
    )
    lstm_fc = nn.Linear(hidden_size, output_size)

    ltc_optimizer = torch.optim.Adam(ltc_model.parameters(), lr=0.005)
    lstm_optimizer = torch.optim.Adam(
        list(lstm_model.parameters()) + list(lstm_fc.parameters()), lr=0.005
    )

    print("\n训练LTC和LSTM...")
    ltc_losses = []
    lstm_losses = []

    for epoch in range(200):
        ltc_optimizer.zero_grad()
        ltc_out, _ = ltc_model(x_train)
        ltc_loss = nn.MSELoss()(ltc_out, y_train)
        ltc_loss.backward()
        torch.nn.utils.clip_grad_norm_(ltc_model.parameters(), 1.0)
        ltc_optimizer.step()
        ltc_losses.append(ltc_loss.item())

        lstm_optimizer.zero_grad()
        lstm_out, (hn, cn) = lstm_model(x_train)
        lstm_pred = lstm_fc(lstm_out)
        lstm_loss = nn.MSELoss()(lstm_pred, y_train)
        lstm_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(lstm_model.parameters()) + list(lstm_fc.parameters()), 1.0
        )
        lstm_optimizer.step()
        lstm_losses.append(lstm_loss.item())

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1:3d}: "
                  f"LTC Loss={ltc_loss.item():.4f}, "
                  f"LSTM Loss={lstm_loss.item():.4f}")

    with torch.no_grad():
        ltc_final, _ = ltc_model(x_train[:1])
        lstm_final, _ = lstm_model(x_train[:1])
        lstm_pred_final = lstm_fc(lstm_final)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    axes[0].plot(t, signal_clean, 'k-', linewidth=2, label='目标 sin(t)')
    axes[0].plot(t, x_train[0, :, 0].numpy(), 'gray', alpha=0.5, linewidth=1, label='带噪声输入')
    axes[0].plot(t, ltc_final[0, :, 0].numpy(), 'r-', linewidth=1.5, label='LTC输出')
    axes[0].set_title('LTC: 噪声中的正弦波恢复')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, signal_clean, 'k-', linewidth=2, label='目标 sin(t)')
    axes[1].plot(t, x_train[0, :, 0].numpy(), 'gray', alpha=0.5, linewidth=1, label='带噪声输入')
    axes[1].plot(t, lstm_pred_final[0, :, 0].numpy(), 'b-', linewidth=1.5, label='LSTM输出')
    axes[1].set_title('LSTM: 噪声中的正弦波恢复')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lnn_series/04_sine_robustness.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/04_sine_robustness.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ltc_losses, 'r-', linewidth=1, label='LTC Loss', alpha=0.8)
    ax.plot(lstm_losses, 'b-', linewidth=1, label='LSTM Loss', alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('训练损失对比')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('lnn_series/04_training_loss.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/04_training_loss.png")


def demo_irregular_time_series():
    """演示: 不规则时间序列处理"""
    print("\n" + "=" * 60)
    print("演示3: 不规则时间序列 —— LTC的dt感知能力")
    print("=" * 60)

    torch.manual_seed(42)

    input_size, hidden_size, output_size = 1, 16, 1
    model = LTCModel(input_size, hidden_size, output_size,
                     ode_solver="semi_implicit", num_steps=4)

    t_uniform = np.linspace(0, 5, 50)
    dt_uniform = np.diff(t_uniform, prepend=0)
    dt_uniform[0] = dt_uniform[1]

    np.random.seed(42)
    t_irregular = np.sort(np.random.uniform(0, 5, 50))
    dt_irregular = np.diff(t_irregular, prepend=0)
    dt_irregular[0] = dt_irregular[1]

    signal_uniform = np.sin(2 * np.pi * 0.5 * t_uniform)
    signal_irregular = np.sin(2 * np.pi * 0.5 * t_irregular)

    x_uniform = torch.tensor(signal_uniform.reshape(1, -1, 1), dtype=torch.float32)
    dt_uniform_t = torch.tensor(dt_uniform.reshape(1, -1, 1), dtype=torch.float32)

    x_irregular = torch.tensor(signal_irregular.reshape(1, -1, 1), dtype=torch.float32)
    dt_irregular_t = torch.tensor(dt_irregular.reshape(1, -1, 1), dtype=torch.float32)

    with torch.no_grad():
        out_uniform, _ = model(x_uniform, dt_uniform_t)
        out_irregular, _ = model(x_irregular, dt_irregular_t)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))

    axes[0].scatter(t_uniform, signal_uniform, c='blue', s=20, zorder=3, label='均匀采样点')
    axes[0].plot(t_uniform, out_uniform[0, :, 0].numpy(), 'r-', linewidth=1.5, label='LTC输出')
    axes[0].set_title('均匀采样 (dt ~ 恒定)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(t_irregular, signal_irregular, c='green', s=20, zorder=3, label='非均匀采样点')
    axes[1].plot(t_irregular, out_irregular[0, :, 0].numpy(), 'r-', linewidth=1.5, label='LTC输出')
    axes[1].set_title('非均匀采样 (dt 随机) —— LTC通过dt感知时间间隔')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lnn_series/04_irregular_time.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/04_irregular_time.png")
    print("  LTC通过dt参数感知时间间隔, 对非均匀采样天然鲁棒")


def demo_ltc_parameter_analysis():
    """演示: LTC参数的物理意义分析"""
    print("\n" + "=" * 60)
    print("演示4: LTC参数物理意义分析")
    print("=" * 60)

    torch.manual_seed(42)
    input_size, hidden_size = 2, 4
    cell = LTCCell(input_size, hidden_size, ode_solver="semi_implicit", num_steps=4)

    print("\nLTC核心参数及其物理含义:")
    print(f"  G_L (漏电导): {cell.G_L.data.numpy().round(3)}")
    print("    -> 控制状态回归静息电位的速度, 越大遗忘越快")
    print(f"  A (平衡电位): {cell.A.data.numpy().round(3)}")
    print("    -> 每个突触输入的'目标水位', 状态被拉向A")
    print(f"  μ (突触调制): {cell.mu.data.numpy().round(3)}")
    print("    -> 控制突触输入的强度/电导率")

    x = torch.randn(1, input_size)
    h = torch.zeros(1, hidden_size)
    dt = torch.ones(1, 1) * 0.1

    with torch.no_grad():
        sigma = cell._compute_conductance(x, h)
        tau_sys, S = cell._compute_dynamics(x, h)

    print(f"\n当前输入下的突触激活 σ: {sigma.numpy().round(3).flatten()}")
    print(f"系统时间常数 τ_sys: {tau_sys.numpy().round(3).flatten()}")
    print(f"系统稳态 S: {S.numpy().round(3).flatten()}")
    print("\n  τ_sys小 -> 快速响应(信号剧烈时)")
    print("  τ_sys大 -> 保留记忆(信号平稳时)")


if __name__ == "__main__":
    demo_ltc_cell_basics()
    demo_sine_wave_robustness()
    demo_irregular_time_series()
    demo_ltc_parameter_analysis()

    print("\n" + "=" * 60)
    print("系列四总结:")
    print("  1. LTCCell三大模块: 输入电导/系统时间常数/数值积分器")
    print("  2. 三种求解器: Euler(快但粗)/RK4(均衡)/Semi-implicit(推荐)")
    print("  3. 半隐式方法利用LTC解析结构, 精确且稳定")
    print("  4. LTC通过dt感知时间, 对非均匀采样天然鲁棒")
    print("  5. 物理参数(G_L, A, μ)具有可解释性")
    print("=" * 60)
