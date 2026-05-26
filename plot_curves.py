import re
import os
import matplotlib.pyplot as plt

def extract_loss(log_path):
    """从指定的日志文件中提取训练步数和 Loss 值"""
    steps = []
    losses = []
    # 精准匹配格式：step   200 | loss 3.1254
    pattern = re.compile(r"step\s+(\d+)\s*\|\s*loss\s+([0-9\.]+)")
    
    if not os.path.exists(log_path):
        print(f"[警告] 文件不存在: {log_path}")
        return steps, losses
        
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                steps.append(int(match.group(1)))
                losses.append(float(match.group(2)))
    return steps, losses

def main():
    baseline_log = "outputs/baseline/train.log"
    linear_log = "outputs/linear/train.log"
    
    print("开始提取日志数据...")
    steps_base, losses_base = extract_loss(baseline_log)
    steps_lin, losses_lin = extract_loss(linear_log)
    
    if not steps_base or not steps_lin:
        print("[错误] 未能成功提取到 Loss 数据。请检查 outputs/ 目录下的日志文件是否存在且包含 'step X | loss Y' 行。")
        return
        
    print(f"成功提取 Baseline 数据点共 {len(steps_base)} 个")
    print(f"成功提取 Linear 数据点共 {len(steps_lin)} 个")
    
    # 开始绘图
    plt.figure(figsize=(10, 6))
    
    # 绘制折线图，设置线宽和柔和的学术配色
    plt.plot(steps_base, losses_base, label="Cosine Schedule (Baseline)", color="royalblue", linewidth=1.5, alpha=0.9)
    plt.plot(steps_lin, losses_lin, label="Linear Schedule (Comparison)", color="darkorange", linewidth=1.5, alpha=0.9)
    
    # 标注图表信息
    plt.xlabel("Training Steps", fontsize=11, fontweight='bold')
    plt.ylabel("Loss", fontsize=11, fontweight='bold')
    plt.title("Discrete Diffusion Loss Comparison: Cosine vs. Linear Masking Schedule", fontsize=12, fontweight='bold', pad=15)
    plt.legend(fontsize=10, loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    
    # 自动紧凑布局并保存高分辨率图像
    output_img = "outputs/loss_comparison.png"
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"\n[INFO] 成功生成 Loss 对比图，并已保存至: {output_img}")

if __name__ == "__main__":
    main()