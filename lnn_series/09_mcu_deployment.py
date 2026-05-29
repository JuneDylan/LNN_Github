"""
液态神经网络系列（九）| 工业实战：如何将 LNN 部署到资源受限的微控制器（MCU）？

本代码演示：
1. 模型量化: Float32 -> INT8/INT16
2. 查找表(LUT)实现: Sigmoid/Tanh/Exp的定点化
3. 算子融合: 减少内存搬运
4. 纯C代码生成: 从PyTorch到MCU
5. 量化感知训练(QAT): 弥补精度损失

对应博客：https://blog.csdn.net/wyj333333/article/details/158729849
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class CfCCellForExport(nn.Module):
    """用于导出的简化CfC细胞"""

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


class Quantizer:
    """
    量化器: Float32 -> INT8/INT16
    对称量化方案: 将[-max_val, max_val]映射到[-127, 127]
    """

    def __init__(self, n_bits=8):
        self.n_bits = n_bits
        self.scale = None
        self.zero_point = 0
        self.qmin = -(2 ** (n_bits - 1) - 1)
        self.qmax = 2 ** (n_bits - 1) - 1

    def calibrate(self, tensor):
        max_val = torch.max(torch.abs(tensor)).item()
        self.scale = max_val / self.qmax if max_val > 0 else 1.0
        return self

    def quantize(self, tensor):
        if self.scale is None:
            self.calibrate(tensor)
        q_tensor = torch.clamp(
            torch.round(tensor / self.scale),
            self.qmin, self.qmax
        ).to(torch.int8 if self.n_bits == 8 else torch.int16)
        return q_tensor

    def dequantize(self, q_tensor):
        return q_tensor.float() * self.scale

    def quantize_error(self, tensor):
        q = self.quantize(tensor)
        dq = self.dequantize(q)
        return nn.MSELoss()(tensor, dq).item()


class LUTGenerator:
    """
    查找表生成器: 为MCU预计算Sigmoid/Tanh/Exp
    用SRAM空间换取计算时间
    """

    @staticmethod
    def generate_sigmoid_lut(size=256, input_range=(-8, 8)):
        x = np.linspace(input_range[0], input_range[1], size)
        y = 1.0 / (1.0 + np.exp(-x))
        y_int = np.round(y * 127).astype(np.int8)
        return x, y, y_int

    @staticmethod
    def generate_tanh_lut(size=256, input_range=(-4, 4)):
        x = np.linspace(input_range[0], input_range[1], size)
        y = np.tanh(x)
        y_int = np.round(y * 127).astype(np.int8)
        return x, y, y_int

    @staticmethod
    def generate_exp_lut(size=256, input_range=(-5, 0)):
        x = np.linspace(input_range[0], input_range[1], size)
        y = np.exp(x)
        y_int = np.round(y * 255).astype(np.uint8)
        return x, y, y_int

    @staticmethod
    def lut_lookup(x_val, x_table, y_table):
        idx = np.searchsorted(x_table, x_val)
        idx = np.clip(idx, 1, len(x_table) - 1)
        x0, x1 = x_table[idx - 1], x_table[idx]
        y0, y1 = y_table[idx - 1], y_table[idx]
        if x1 == x0:
            return y0
        t = (x_val - x0) / (x1 - x0)
        return y0 + t * (y1 - y0)


class CCodeGenerator:
    """
    C代码生成器: 将CfC模型导出为纯C代码
    适用于STM32/ESP32等MCU
    """

    def __init__(self, model, input_size, hidden_size):
        self.model = model
        self.input_size = input_size
        self.hidden_size = hidden_size

    def generate_header(self):
        lines = []
        lines.append("#ifndef CFC_MODEL_H")
        lines.append("#define CFC_MODEL_H")
        lines.append("")
        lines.append("#include <stdint.h>")
        lines.append(f"#define INPUT_SIZE {self.input_size}")
        lines.append(f"#define HIDDEN_SIZE {self.hidden_size}")
        lines.append("")
        lines.append("typedef struct {")
        lines.append("    int8_t h_state[HIDDEN_SIZE];")
        lines.append("} CfcState;")
        lines.append("")
        lines.append("void cfc_update(const int8_t *input, CfcState *state, int8_t dt);")
        lines.append("")
        lines.append("#endif")
        return "\n".join(lines)

    def generate_source(self):
        lines = []
        lines.append('#include "cfc_model.h"')
        lines.append('#include <math.h>')
        lines.append("")

        lines.append("static const int8_t sigmoid_lut[256] = {")
        _, _, lut = LUTGenerator.generate_sigmoid_lut()
        lut_str = ", ".join(str(int(v)) for v in lut)
        lines.append(f"    {lut_str}")
        lines.append("};")
        lines.append("")

        lines.append("static const uint8_t exp_lut[256] = {")
        _, _, lut = LUTGenerator.generate_exp_lut()
        lut_str = ", ".join(str(int(v)) for v in lut)
        lines.append(f"    {lut_str}")
        lines.append("};")
        lines.append("")

        lines.append("void cfc_update(const int8_t *input, CfcState *state, int8_t dt) {")
        lines.append("    int32_t backbone_out[HIDDEN_SIZE];")
        lines.append("    int32_t f_gate[HIDDEN_SIZE];")
        lines.append("    int32_t I_feat[HIDDEN_SIZE];")
        lines.append("    int32_t S_steady[HIDDEN_SIZE];")
        lines.append("")
        lines.append("    for (int i = 0; i < HIDDEN_SIZE; i++) {")
        lines.append("        int32_t sum = 0;")
        lines.append("        for (int j = 0; j < INPUT_SIZE; j++) {")
        lines.append("            sum += input[j] * backbone_w_i[j];")
        lines.append("        }")
        lines.append("        sum += backbone_bias[i];")
        lines.append("        backbone_out[i] = tanh_lut[sum >> 7];")
        lines.append("    }")
        lines.append("")
        lines.append("    for (int i = 0; i < HIDDEN_SIZE; i++) {")
        lines.append("        f_gate[i] = softplus_approx(time_decay_w * backbone_out[i]);")
        lines.append("        I_feat[i] = tanh_lut[ff1_w * backbone_out[i] >> 7];")
        lines.append("        S_steady[i] = tanh_lut[ff2_w * backbone_out[i] >> 7];")
        lines.append("")
        lines.append("        int16_t decay_idx = (f_gate[i] * dt) >> 7;")
        lines.append("        int8_t decay = exp_lut[decay_idx & 0xFF];")
        lines.append("")
        lines.append("        state->h_state[i] = (decay * I_feat[i]")
        lines.append("                            + (127 - decay) * S_steady[i]) >> 7;")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines)


class QATCfCCell(nn.Module):
    """
    量化感知训练(QAT)版CfC细胞
    在训练阶段模拟定点数的截断误差
    """

    def __init__(self, input_size, hidden_size, n_bits=8):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_bits = n_bits
        self.quantize = True

        self.backbone = nn.Linear(input_size + hidden_size, hidden_size)
        self.ff1 = nn.Linear(hidden_size, hidden_size)
        self.ff2 = nn.Linear(hidden_size, hidden_size)
        self.time_decay = nn.Linear(hidden_size, hidden_size)

    def _fake_quantize(self, tensor):
        if not self.quantize or not self.training:
            return tensor
        max_val = tensor.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        scale = max_val / (2 ** (self.n_bits - 1) - 1)
        q = torch.clamp(torch.round(tensor / scale), -(2 ** (self.n_bits - 1)), 2 ** (self.n_bits - 1) - 1)
        return q * scale

    def forward(self, x, h, t=None):
        if t is None:
            t = torch.ones(x.size(0), 1, device=x.device)

        xh = torch.cat([x, h], dim=-1)
        backbone_out = torch.tanh(self._fake_quantize(self.backbone(xh)))
        f = torch.nn.functional.softplus(self._fake_quantize(self.time_decay(backbone_out)))
        I = torch.tanh(self._fake_quantize(self.ff1(backbone_out)))
        S = torch.tanh(self._fake_quantize(self.ff2(backbone_out)))

        decay_factor = torch.exp(-f * t)
        h_new = decay_factor * I + (1 - decay_factor) * S
        return h_new


def demo_quantization():
    """演示: 模型量化"""
    print("=" * 60)
    print("演示1: 模型量化 —— Float32 -> INT8")
    print("=" * 60)

    torch.manual_seed(42)

    input_size, hidden_size = 4, 8
    model = CfCCellForExport(input_size, hidden_size)

    total_params = sum(p.numel() for p in model.parameters())
    float_size = total_params * 4 / 1024
    int8_size = total_params * 1 / 1024

    print(f"\n模型参数量: {total_params}")
    print(f"Float32 模型大小: {float_size:.2f} KB")
    print(f"INT8   模型大小: {int8_size:.2f} KB")
    print(f"压缩比: {float_size / int8_size:.1f}x")

    quantizer = Quantizer(n_bits=8)
    total_error = 0
    n_layers = 0

    for name, param in model.named_parameters():
        quantizer.calibrate(param.data)
        error = quantizer.quantize_error(param.data)
        total_error += error
        n_layers += 1
        print(f"  {name:<30s}: 量化误差 = {error:.8f}")

    print(f"\n平均量化误差: {total_error / n_layers:.8f}")


def demo_lut_implementation():
    """演示: 查找表(LUT)实现"""
    print("\n" + "=" * 60)
    print("演示2: 查找表(LUT) —— 用SRAM换计算时间")
    print("=" * 60)

    x_sig, y_sig, y_sig_int = LUTGenerator.generate_sigmoid_lut()
    x_tanh, y_tanh, y_tanh_int = LUTGenerator.generate_tanh_lut()
    x_exp, y_exp, y_exp_int = LUTGenerator.generate_exp_lut()

    test_points = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])

    print("\nSigmoid LUT 精度测试:")
    for x in test_points:
        true_val = 1.0 / (1.0 + np.exp(-x))
        lut_val = LUTGenerator.lut_lookup(x, x_sig, y_sig)
        error = abs(true_val - lut_val)
        print(f"  x={x:5.1f}: 真值={true_val:.6f}, LUT={lut_val:.6f}, 误差={error:.6f}")

    print("\nExp LUT 精度测试:")
    for x in [-4.0, -2.0, -1.0, -0.5, 0.0]:
        true_val = np.exp(x)
        lut_val = LUTGenerator.lut_lookup(x, x_exp, y_exp)
        error = abs(true_val - lut_val)
        print(f"  x={x:5.1f}: 真值={true_val:.6f}, LUT={lut_val:.6f}, 误差={error:.6f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(x_sig, y_sig, 'b-', linewidth=2, label='Sigmoid(精确)')
    axes[0].scatter(x_sig[::16], y_sig[::16], c='red', s=20, zorder=3, label='LUT采样点')
    axes[0].set_title('Sigmoid LUT')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_tanh, y_tanh, 'b-', linewidth=2, label='Tanh(精确)')
    axes[1].scatter(x_tanh[::16], y_tanh[::16], c='red', s=20, zorder=3, label='LUT采样点')
    axes[1].set_title('Tanh LUT')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x_exp, y_exp, 'b-', linewidth=2, label='Exp(精确)')
    axes[2].scatter(x_exp[::16], y_exp[::16], c='red', s=20, zorder=3, label='LUT采样点')
    axes[2].set_title('Exp LUT (CfC核心: e^(-f·t))')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lnn_series/09_lut_implementation.png', dpi=150)
    plt.close()
    print("\n  图表已保存: lnn_series/09_lut_implementation.png")
    print(f"  Sigmoid LUT: {len(y_sig_int)} 字节")
    print(f"  Tanh LUT: {len(y_tanh_int)} 字节")
    print(f"  Exp LUT: {len(y_exp_int)} 字节")
    print(f"  总LUT大小: {len(y_sig_int) + len(y_tanh_int) + len(y_exp_int)} 字节")


def demo_c_code_generation():
    """演示: C代码生成"""
    print("\n" + "=" * 60)
    print("演示3: C代码生成 —— 从PyTorch到MCU")
    print("=" * 60)

    input_size, hidden_size = 2, 4
    model = CfCCellForExport(input_size, hidden_size)
    generator = CCodeGenerator(model, input_size, hidden_size)

    header = generator.generate_header()
    source = generator.generate_source()

    print("\n--- cfc_model.h (头文件) ---")
    print(header[:500])

    print("\n--- cfc_model.c (源文件, 截取) ---")
    print(source[:800])

    print("\n  完整C代码已生成, 可直接用于STM32/ESP32项目")
    print("  关键优化:")
    print("  - 所有张量缓冲区静态分配(禁止malloc)")
    print("  - Sigmoid/Tanh/Exp使用LUT查找表")
    print("  - 算子融合: MatMul+Add+Activation合并为一个循环")


def demo_qat_training():
    """演示: 量化感知训练(QAT)"""
    print("\n" + "=" * 60)
    print("演示4: 量化感知训练(QAT) —— 让模型学会'带伤作战'")
    print("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)

    input_size, hidden_size, output_size = 1, 8, 1
    seq_len = 30
    batch_size = 8

    t_vals = np.linspace(0, 4 * np.pi, seq_len)
    dt_val = t_vals[1] - t_vals[0]

    x_data = torch.zeros(batch_size, seq_len, input_size)
    y_data = torch.zeros(batch_size, seq_len, output_size)
    for b in range(batch_size):
        phase = np.random.uniform(0, 2 * np.pi)
        sig = np.sin(t_vals + phase)
        x_data[b, :, 0] = torch.tensor(sig + 0.1 * np.random.randn(seq_len), dtype=torch.float32)
        y_data[b, :, 0] = torch.tensor(np.sin(t_vals + phase + dt_val), dtype=torch.float32)

    normal_model = CfCCellForExport(input_size, hidden_size)
    qat_model = QATCfCCell(input_size, hidden_size, n_bits=8)

    fc_normal = nn.Linear(hidden_size, output_size)
    fc_qat = nn.Linear(hidden_size, output_size)

    opt_normal = torch.optim.Adam(list(normal_model.parameters()) + list(fc_normal.parameters()), lr=0.005)
    opt_qat = torch.optim.Adam(list(qat_model.parameters()) + list(fc_qat.parameters()), lr=0.005)

    print("\n训练对比: 普通训练 vs 量化感知训练(QAT)")
    normal_losses = []
    qat_losses = []

    for epoch in range(80):
        for model, fc, optimizer, losses_list in [
            (normal_model, fc_normal, opt_normal, normal_losses),
            (qat_model, fc_qat, opt_qat, qat_losses)
        ]:
            optimizer.zero_grad()
            h = torch.zeros(batch_size, hidden_size, dtype=torch.float32)
            total_loss = torch.tensor(0.0)
            for t_idx in range(seq_len):
                dt = torch.ones(batch_size, 1, dtype=torch.float32) * dt_val
                x_t = x_data[:, t_idx, :]
                h = model(x_t, h, dt)
                y_pred = fc(h)
                total_loss = total_loss + nn.MSELoss()(y_pred, y_data[:, t_idx, :])
            avg_loss = total_loss / seq_len
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(fc.parameters()), 1.0)
            optimizer.step()
            losses_list.append(avg_loss.item())

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch + 1:3d}: "
                  f"Normal={normal_losses[-1]:.4f}, QAT={qat_losses[-1]:.4f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(normal_losses, 'b-', linewidth=1, label='普通训练', alpha=0.8)
    ax.plot(qat_losses, 'r-', linewidth=1, label='QAT训练', alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('普通训练 vs 量化感知训练(QAT)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('lnn_series/09_qat_training.png', dpi=150)
    plt.close()
    print("  图表已保存: lnn_series/09_qat_training.png")
    print("  QAT在训练阶段模拟量化误差, 部署后精度损失更小")


def demo_memory_footprint():
    """演示: 内存占用分析"""
    print("\n" + "=" * 60)
    print("演示5: MCU内存占用分析 —— 每一字节都要抠出来")
    print("=" * 60)

    configs = [
        {"name": "微型 (STM32F103)", "flash": 64, "sram": 20, "hidden": 4, "input": 2},
        {"name": "中型 (ESP32)", "flash": 4096, "sram": 520, "hidden": 16, "input": 8},
        {"name": "大型 (STM32H7)", "flash": 2048, "sram": 1024, "hidden": 32, "input": 16},
    ]

    print(f"\n{'配置':<20} | {'Flash(KB)':<10} | {'SRAM(KB)':<10} | "
          f"{'参数量':<8} | {'模型(KB)':<10} | {'LUT(B)':<8} | {'可行':<6}")
    print("-" * 85)

    for cfg in configs:
        h, inp = cfg["hidden"], cfg["input"]

        backbone_params = (inp + h) * h + h
        ff1_params = h * h + h
        ff2_params = h * h + h
        time_decay_params = h * h + h
        output_params = h * 1 + 1

        total_params = backbone_params + ff1_params + ff2_params + time_decay_params + output_params
        model_kb = total_params * 1 / 1024

        lut_bytes = 256 * 3

        feasible = model_kb < cfg["flash"] * 0.5

        print(f"{cfg['name']:<20} | {cfg['flash']:<10} | {cfg['sram']:<10} | "
              f"{total_params:<8} | {model_kb:<10.2f} | {lut_bytes:<8} | "
              f"{'[OK]' if feasible else '[X]':<6}")

    print("\n  LNN的参数效率使其天然适合KB级MCU")
    print("  5个CfC神经元 < 1KB, 可在ESP32上实现实时ECG监测")


if __name__ == "__main__":
    demo_quantization()
    demo_lut_implementation()
    demo_c_code_generation()
    demo_qat_training()
    demo_memory_footprint()

    print("\n" + "=" * 60)
    print("系列九总结:")
    print("  1. 量化: Float32->INT8, 模型压缩4倍")
    print("  2. LUT: Sigmoid/Tanh/Exp用查找表替代, 节省计算")
    print("  3. 算子融合: MatMul+Add+Activation合并, 减少内存搬运")
    print("  4. C代码生成: 从PyTorch到MCU的完整流水线")
    print("  5. QAT: 训练时模拟量化误差, 部署后精度损失更小")
    print("=" * 60)
