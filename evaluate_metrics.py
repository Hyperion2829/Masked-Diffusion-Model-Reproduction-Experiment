# evaluate_metrics.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import math
from collections import Counter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 基础模型与词表配置 (必须与 train 一致)
max_len = 16
n_embd = 64
n_head = 4
n_layer = 4
T = 50

# 1. 载入真实数据集
script_dir = os.path.dirname(os.path.abspath(__file__))
names_path = os.path.join(script_dir, "data/names.txt")
with open(names_path, "r", encoding="utf-8") as f:
    real_names = set(line.strip().lower() for line in f if line.strip())

all_real_chars = "".join(real_names)
real_counts = Counter(all_real_chars)
total_real_chars = sum(real_counts.values())
real_dist = {char: count / total_real_chars for char, count in real_counts.items()}

# === 声明极简 RMSNorm, SelfAttention, MLP, TransformerBlock, DiffusionTransformer ===
class RMSNorm(nn.Module):
    def __init__(self, dim):
        super(RMSNorm, self).__init__()
        self.scale = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8) * self.scale

class SelfAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super(SelfAttention, self).__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
    def forward(self, x):
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        att = F.softmax(att, dim=-1)
        out = att @ v
        out = out.transpose(1, 2).contiguous().view(batch, length, dim)
        return self.proj(out)

class MLP(nn.Module):
    def __init__(self, n_embd):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)
    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super(TransformerBlock, self).__init__()
        self.norm1 = RMSNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head)
        self.norm2 = RMSNorm(n_embd)
        self.mlp = MLP(n_embd)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class DiffusionTransformer(nn.Module):
    def __init__(self):
        super(DiffusionTransformer, self).__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(max_len, n_embd)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, n_embd),
            nn.GELU(),
            nn.Linear(n_embd, n_embd),
        )
        self.blocks = nn.ModuleList([TransformerBlock(n_embd, n_head) for _ in range(n_layer)])
        self.norm_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, x_t, t, scheduler_type="cosine"):
        _, length = x_t.shape
        tok = self.tok_emb(x_t)
        pos = self.pos_emb(torch.arange(length, device=x_t.device))
        t_norm = torch.tensor([[t / float(T)]], dtype=torch.float, device=x_t.device)
        t_emb = self.time_mlp(t_norm)
        h = tok + pos + t_emb.unsqueeze(1)
        for block in self.blocks:
            h = block(h)
        h = self.norm_f(h)
        return self.lm_head(h)

# 字符表解码配置
chars = sorted(set("".join(real_names)))
PAD_TOKEN = len(chars)
MASK_TOKEN = len(chars) + 1
vocab_size = len(chars) + 2
char_to_id = {c: i for i, c in enumerate(chars)}
id_to_char = {i: c for c, i in char_to_id.items()}
id_to_char[PAD_TOKEN] = "."
id_to_char[MASK_TOKEN] = "_"

def decode(ids):
    return "".join(id_to_char[i.item()] for i in ids).replace(".", "").replace("_", "")

def cosine_mask_rate(t, T_max, s=0.008):
    return 1.0 - math.cos(((t / T_max) + s) / (1 + s) * math.pi / 2) ** 2

def linear_mask_rate(t, T_max):
    return t / float(T_max)

# 2. 逆向并行采样生成函数
@torch.no_grad()
def generate_samples(model, num_samples, scheduler_type="cosine"):
    model.eval()
    x = torch.full((num_samples, max_len), MASK_TOKEN, dtype=torch.long, device=device)
    
    # 动态选择调度函数
    mask_rate_fn = cosine_mask_rate if scheduler_type == "cosine" else lambda t, T_max: linear_mask_rate(t, T_max)
    
    for t in range(T, 0, -1):
        logits = model(x, t, scheduler_type=scheduler_type)
        probs = F.softmax(logits / 0.8, dim=-1) # 使用标准温度 0.8
        flat_probs = probs.view(-1, vocab_size)
        x0_pred = torch.multinomial(flat_probs, 1).view(num_samples, max_len)

        target_rate = mask_rate_fn(t - 1, T) if t > 1 else 0.0
        current_rate = mask_rate_fn(t, T)
        is_masked = x == MASK_TOKEN

        if target_rate > 0 and current_rate > 0:
            max_probs, _ = probs.max(dim=-1)
            max_probs[~is_masked] = float("inf")
            
            for i in range(num_samples):
                masked_pos = is_masked[i].nonzero(as_tuple=True)[0]
                if len(masked_pos) == 0:
                    continue
                conf = max_probs[i][masked_pos]
                sorted_idx = conf.argsort()
                n_keep = int(len(masked_pos) * target_rate / max(current_rate, 1e-8))
                n_keep = min(n_keep, len(masked_pos))
                unmask_idx = masked_pos[sorted_idx[n_keep:]]
                x[i, unmask_idx] = x0_pred[i, unmask_idx]
        else:
            x[is_masked] = x0_pred[is_masked]
            
    return [decode(x[i]) for i in range(num_samples)]

# 3. 量化评估函数 (自动保存 1000 个大样本并输出/保存对比报告)
def run_evaluation_and_save():
    print("[INFO] 开始加载模型权重并动态采样生成 1000 个大样本...")
    
    # A. 实例化并加载 Baseline (Cosine)
    model_base = DiffusionTransformer().to(device)
    model_base.load_state_dict(torch.load("outputs/baseline/model.pt", map_location=device))
    samples_base = generate_samples(model_base, num_samples=1000, scheduler_type="cosine")
    
    # 保存基线大样本
    base_save_path = "outputs/baseline/samples_large.txt"
    with open(base_save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(samples_base))
    print(f"  -> 基线大样本集已保存至: {base_save_path}")

    # B. 实例化并加载 Linear 对比模型
    model_linear = DiffusionTransformer().to(device)
    model_linear.load_state_dict(torch.load("outputs/linear/model.pt", map_location=device))
    samples_linear = generate_samples(model_linear, num_samples=1000, scheduler_type="linear")
    
    # 保存线性大样本
    linear_save_path = "outputs/linear/samples_large.txt"
    with open(linear_save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(samples_linear))
    print(f"  -> 线性大样本集已保存至: {linear_save_path}")

    # C. 计算统计指标并整合为报告
    report_lines = []
    report_lines.append("=" * 65)
    report_lines.append("  离散扩散模型生成质量高可信度量化评估报告 (采样数: 1000)")
    report_lines.append("=" * 65 + "\n")

    for gen_names, label in [(samples_base, "实验 A (Baseline - 余弦调度)"), (samples_linear, "实验 B (Linear - 线性调度)")]:
        total_gen = len(gen_names)
        
        # 唯一性
        unique_names = set(gen_names)
        uniqueness = len(unique_names) / total_gen
        
        # 新颖度
        novel_names = [name for name in gen_names if name not in real_names]
        novelty = len(novel_names) / total_gen
        
        # 字符频率
        all_gen_chars = "".join(gen_names)
        gen_counts = Counter(all_gen_chars)
        total_gen_chars = sum(gen_counts.values())
        gen_dist = {char: count / total_gen_chars for char, count in gen_counts.items()}
        
        # JSD 计算
        alphabet = [chr(i) for i in range(ord('a'), ord('z')+1)]
        js_divergence = 0.0
        for char in alphabet:
            p = real_dist.get(char, 0.0)
            q = gen_dist.get(char, 0.0)
            m = 0.5 * (p + q)
            kl_p = p * math.log(p / m) if p > 0 and m > 0 else 0.0
            kl_q = q * math.log(q / m) if q > 0 and m > 0 else 0.0
            js_divergence += 0.5 * (kl_p + kl_q)

        report_lines.append(f"=== {label} ===")
        report_lines.append(f"  - 唯一性 (Uniqueness) : {uniqueness:.2%} ")
        report_lines.append(f"  - 新颖度 (Novelty)    : {novelty:.2%} ")
        report_lines.append(f"  - 字符 JS 散度 (JSD)  : {js_divergence:.4f} ")
        if len(novel_names) > 0:
            report_lines.append(f"  - 泛化生成的新颖名字示例: {', '.join(list(novel_names)[:10])}")
        report_lines.append("-" * 65 + "\n")

    report_text = "\n".join(report_lines)
    
    # 打印到终端
    print("\n" + report_text)
    
    # 写入保存路径
    report_save_path = "outputs/evaluation_report.txt"
    with open(report_save_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"[SUCCESS] 完整的评估报告已成功保存至: {report_save_path}")

if __name__ == "__main__":
    run_evaluation_and_save()