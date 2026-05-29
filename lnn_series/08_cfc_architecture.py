"""
液态神经网络系列（八）| 闭式解的艺术：CfC 架构如何彻底取消 ODE 求解器？

本代码演示：
1. 从LTC微分方程到CfC闭式解的数学推导
2. 从零实现CfCCell: 门控机制替代积分运算
3. CfC vs LTC 性能对比: 速度与精度
4. 使用ncps库的CfC模型
5. CfC的并行计算优势

对应博客：https://blog.csdn.net/wyj333333/article/details/158729837
"""

import torch
import torch.nn as nn
import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class CfCCell(nn.Module):
    """
    从零实现CfC (Closed-form Continuous-time) 细胞

    核心思想: 将LTC的微分方程通过数学近似转化为闭式解
    h(t) = σ(-f·t) ⊙ I(x,θ) + σ(g·t) ⊙ S(x,θ)

    其中:
    - f: 衰减率 (由输入和状态决定)
    - I: 输入特征
    - S: 稳态 (系统最终想达到的目标)
    - t: 时间差 (显式参与计算, 无需积分!)
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.backbone = nn.Linear(input_size + hidden_size, hidden_size)
        self.ff1 = nn.Linear(hidden_size, hidden_size)
        self.ff2 = nn.Linear(hidden_size, hidden_size)
        self.time_decay = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, h, t=None):
        if t is None:
            t = torch.ones(x.size(0), 1, device=x.device)

        xh = torch.cat([x, h], dim=-1)
        backbone_out = torch.tanh(self.backbone(xh))

        f = torch.nn.functional.softplus(self.time_decay(backbone_out))
        I = torch.tanh(self.ff1(backbone_out))
        S = torch.tanh(self.ff2(backbone_out))

        decay_factor = torch.exp(-f * t)
        h_new = decay_factor * I + (1 - decay_factor) * S

        return h_new


class CfCModel(nn.Module):
    """完整CfC模型: CfCCell + 输出层"""

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.cfc_cell = CfCCell(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x_seq, dt_seq=None, h0=None):
        batch_size, seq_len, _ = x_seq.shape
        h = h0 if h0 is not None else torch.zeros(batch_size, self.cfc_cell.hidden_size, device=x_seq.device)

        outputs = []
        for t_idx in range(seq_len):
            x_t = x_seq[:, t_idx, :]
            dt_t = dt_seq[:, t_idx:t_idx + 1] if dt_seq is not None else None
            h = self.cfc_cell(x_t, h, dt_t)
            outputs.append(self.output_layer(h))

        return torch.stack(outputs, dim=1), h


class CfCCellWired(nn.Module):
    """
    带NCP接线的CfC细胞
    使用稀疏结构化连接, 模拟C.elegans神经系统
    """

    def __init__(self, input_size, hidden_size, sparsity=0.5):
        super().__init__()
        self.hidden_size = hidden_size
        self.sparsity = sparsity

        self.backbone = nn.Linear(input_size + hidden_size, hidden_size)
        self.ff1 = nn.Linear(hidden_size, hidden_size)
        self.ff2 = nn.Linear(hidden_size, hidden_size)
        self.time_decay = nn.Linear(hidden_size, hidden_size)

        self._apply_sparsity_mask()

    def _apply_sparsity_mask(self):
        for layer in [self.backbone, self.ff1, self.ff2, self.time_decay]:
            mask = torch.rand_like(layer.weight) > self.sparsity
            layer.weight.data *= mask.float()
            layer.register_buffer('mask', mask.float())

    def forward(self, x, h, t=None):
        if t is None:
            t = torch.ones(x.size(0), 1, device=x.device)

        xh = torch.cat([x, h], dim=-1)
        backbone_out = torch.tanh(self.backbone(xh))

        f = torch.nn.functional.softplus(self.time_decay(backbone_out))
        I = torch.tanh(self.ff1(backbone_out))
        S = torch.tanh(self.ff2(backbone_out))

        decay_factor = torch.exp(-f * t)
        h_new = decay_factor * I + (1 - decay_factor) * S

        return h_new


def demo_cfc_core_formula():
    """演示: CfC核心公式的物理含义"""
    print("=" * 60)
    print("演示1: CfC核心公式 —— 从微分方程到闭式解")
    print("=" * 60)

    print("\nLTC微分方程:")
    print("  dh/dt = -(G_L + Σ w_i*σ_i) * h + Σ w_i*σ_i * A_i")

    print("\nCfC闭式解:")
    print("  h(t) = exp(-f·t) ⊙ I(x,θ) + (1-exp(-f·t)) ⊙ S(x,θ)")

    print("\n各项物理含义:")
    print("  exp(-f·t): 衰减因子 —— 旧信息随时间褪色")
    print("  I(x,θ): 输入特征 —— 当前输入的即时响应")
    print("  S(x,θ): 稳态目标 —— 系统最终想达到的位置")
    print("  f: 衰减率 —— 由输入动态决定, 实现'液态'特性")

    print("\n关键优势:")
    print("  [OK] 无需ODE求解器, 直接代入t即可计算")
    print("  [OK] 推理速度提升10-100倍")
    print("  [OK] 支持并行计算(所有时间点可同时计算)")
    print("  [OK] 梯度传播更稳定(类门控结构)")


def demo_cfc_vs_ltc_speed():
    """演示: CfC vs LTC 速度对比"""
    print("\n" + "=" * 60)
    print("演示2: CfC vs LTC 速度对比")
    print("=" * 60)

    import sys, os, importlib.util
    spec = importlib.util.spec_from_file_location(
        "ltc_cell_from_scratch",
        os.path.join(os.path.dirname(__file__), "04_ltc_cell_from_scratch.py")
    )
    ltc_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ltc_module)
    LTCCell = ltc_module.LTCCell
    LTCModel = ltc_module.LTCModel

    input_size, hidden_size, output_size = 4, 16, 2
    batch_size = 32
    seq_lengths = [50, 100, 200, 500]

    cfc_model = CfCModel(input_size, hidden_size, output_size)
    ltc_model = LTCModel(input_size, hidden_size, output_size,
                         ode_solver="semi_implicit", num_steps=4)

    print(f"\n{'序列长度':>10} | {'CfC时间(ms)':>12} | {'LTC时间(ms)':>12} | {'加速比':>8}")
    print("-" * 50)

    for seq_len in seq_lengths:
        x = torch.randn(batch_size, seq_len, input_size)

        start = time.time()
        for _ in range(5):
            _ = cfc_model(x)
        cfc_time = (time.time() - start) / 5 * 1000

        start = time.time()
        for _ in range(5):
            _ = ltc_model(x)
        ltc_time = (time.time() - start) / 5 * 1000

        speedup = ltc_time / max(cfc_time, 0.01)
        print(f"{seq_len:>10} | {cfc_time:>12.1f} | {ltc_time:>12.1f} | {speedup:>8.1f}x")

    print("\n  CfC无需ODE求解器迭代, 速度优势随序列长度增加而增大")


def demo_cfc_parallel():
    """演示: CfC的并行计算优势"""
    print("\n" + "=" * 60)
    print("演示3: CfC并行计算 —— 突破时序串行瓶颈")
    print("=" * 60)

    print("\n传统RNN/LTC: 必须顺序计算 h(1)->h(2)->...->h(T)")
    print("CfC: 如果已知h(0), 可以并行计算所有h(t)")

    input_size, hidden_size = 4, 16
    batch_size = 8
    seq_len = 50

    cfc_cell = CfCCell(input_size, hidden_size)

    h0 = torch.zeros(batch_size, hidden_size)
    x_seq = torch.randn(batch_size, seq_len, input_size)

    print("\n--- 串行模式 (逐步计算) ---")
    start = time.time()
    h_serial = h0.clone()
    for t in range(seq_len):
        dt = torch.ones(batch_size, 1) * 0.1
        h_serial = cfc_cell(x_seq[:, t, :], h_serial, dt)
    serial_time = (time.time() - start) * 1000
    print(f"  串行耗时: {serial_time:.2f}ms")

    print("\n--- 批量模式 (利用CfC的闭式特性) ---")
    start = time.time()
    dt_batch = torch.ones(batch_size * seq_len, 1) * 0.1
    x_flat = x_seq.reshape(-1, input_size)
    h_expanded = h0.unsqueeze(1).expand(-1, seq_len, -1).reshape(-1, hidden_size)
    h_batch = cfc_cell(x_flat, h_expanded, dt_batch)
    h_parallel = h_batch.reshape(batch_size, seq_len, hidden_size)
    parallel_time = (time.time() - start) * 1000
    print(f"  批量耗时: {parallel_time:.2f}ms")

    print(f"\n  注: 完整并行需要特殊实现(如ncps库), 这里展示概念")
    print("  CfC的闭式解使得并行化成为可能, 而LTC必须串行")


def demo_cfc_training():
    """演示: CfC模型训练 —— 时序预测"""
    print("\n" + "=" * 60)
    print("演示4: CfC训练实战 —— 学习Mackey-Glass混沌序列")
    print("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)

    def mackey_glass(n=1000, tau=17, a=0.2, b=0.1, dt=1.0):
        x = np.zeros(n + tau)
        for i in range(tau):
            x[i] = 1.0 + 0.1 * np.random.randn()
        for i in range(tau, n + tau):
            x[i] = x[i - 1] + dt * (a * x[i - tau] / (1 + x[i - tau] ** 10) - b * x[i - 1])
        return x[tau:]

    mg_series = mackey_glass(600)
    mg_series = (mg_series - mg_series.mean()) / (mg_series.std() + 1e-8)

    window = 10
    X, Y = [], []
    for i in range(len(mg_series) - window):
        X.append(mg_series[i:i + window])
        Y.append(mg_series[i + window])
    X = np.array(X).reshape(-1, window, 1)
    Y = np.array(Y).reshape(-1, 1)

    split = int(0.8 * len(X))
    X_train = torch.tensor(X[:split], dtype=torch.float32)
    Y_train = torch.tensor(Y[:split], dtype=torch.float32)

    input_size, hidden_size, output_size = 1, 32, 1
    model = CfCModel(input_size, hidden_size, output_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.MSELoss()

    print("\n训练CfC模型...")
    losses = []
    for epoch in range(100):
        optimizer.zero_grad()
        pred, _ = model(X_train)
        pred_last = pred[:, -1, :]
        loss = criterion(pred_last, Y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 25 == 0:
            print(f"  Epoch {epoch + 1:3d}, Loss: {loss.item():.6f}")

    with torch.no_grad():
        pred_final, _ = model(X_train)
        pred_vals = pred_final[:, -1, 0].numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(Y_train.numpy().flatten(), 'b-', linewidth=1, alpha=0.7, label='目标')
    axes[0].plot(pred_vals, 'r-', linewidth=1, alpha=0.7, label='CfC预测')
    axes[0].set_title('Mackey-Glass混沌序列预测')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(losses, 'g-', linewidth=1)
    axes[1].set_title('训练损失')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MSE Loss')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lnn_series/08_cfc_training.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/08_cfc_training.png")


def demo_ncps_cfc():
    """演示: 使用ncps库的CfC模型"""
    print("\n" + "=" * 60)
    print("演示5: ncps库 —— CfC + AutoNCP 实战")
    print("=" * 60)

    try:
        from ncps.torch import CfC, LTC
        from ncps.wirings import AutoNCP

        input_size = 20
        wiring = AutoNCP(28, 4)

        print("\n1. 全连接CfC:")
        cfc_fc = CfC(input_size, 28)
        x = torch.randn(2, 10, input_size)
        h0 = torch.zeros(2, 28)
        out, hn = cfc_fc(x, h0)
        print(f"   输出形状: {out.shape}, 参数量: {sum(p.numel() for p in cfc_fc.parameters())}")

        print("\n2. AutoNCP接线CfC (稀疏连接):")
        cfc_ncp = CfC(input_size, wiring)
        out_ncp, hn_ncp = cfc_ncp(x, h0)
        print(f"   输出形状: {out_ncp.shape}, 参数量: {sum(p.numel() for p in cfc_ncp.parameters())}")

        print("\n3. AutoNCP接线LTC (对比):")
        ltc_ncp = LTC(input_size, wiring)
        out_ltc, hn_ltc = ltc_ncp(x, h0)
        print(f"   输出形状: {out_ltc.shape}, 参数量: {sum(p.numel() for p in ltc_ncp.parameters())}")

        print("\nCfC vs LTC 对比:")
        print(f"  {'特性':<16} | {'LTC':<20} | {'CfC':<20}")
        print(f"  {'-' * 16} | {'-' * 20} | {'-' * 20}")
        print(f"  {'计算引擎':<16} | {'ODE Solver':<20} | {'纯张量运算':<20}")
        print(f"  {'推理延迟':<16} | {'高且不稳定':<20} | {'极低且恒定':<20}")
        print(f"  {'训练效率':<16} | {'串行, 慢':<20} | {'并行, 快':<20}")
        print(f"  {'部署难度':<16} | {'需ODE库':<20} | {'极简(任意框架)':<20}")

    except ImportError:
        print("  ncps库未安装, 请运行: pip install ncps")


if __name__ == "__main__":
    demo_cfc_core_formula()
    demo_cfc_vs_ltc_speed()
    demo_cfc_parallel()
    demo_cfc_training()
    demo_ncps_cfc()

    print("\n" + "=" * 60)
    print("系列八总结:")
    print("  1. CfC: 将LTC微分方程转化为闭式解, 无需ODE求解器")
    print("  2. 核心公式: h(t) = exp(-f·t)·I + (1-exp(-f·t))·S")
    print("  3. 速度提升10-100倍, 支持并行计算")
    print("  4. 门控机制天然控制梯度, 处理超长时序更稳定")
    print("  5. ncps.torch.CfC + AutoNCP: 工业级开箱即用")
    print("=" * 60)
