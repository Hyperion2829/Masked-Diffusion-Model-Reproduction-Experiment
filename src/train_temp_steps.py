# src/train_temp_steps.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import math

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------------------------------------------------------------------
# 复用网络结构与基本配置
# ---------------------------------------------------------------------------
max_len = 16
n_embd = 64
n_head = 4
n_layer = 4
T = 50  # 默认的最大 T

# 加载字符集映射
script_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(script_dir, "../data/names.txt"), "r") as f:
    names = [line.strip().lower() for line in f if line.strip()]

chars = sorted(set("".join(names)))
PAD_TOKEN = len(chars)
MASK_TOKEN = len(chars) + 1
vocab_size = len(chars) + 2

char_to_id = {c: i for i, c in enumerate(chars)}
id_to_char = {i: c for c, i in char_to_id.items()}
id_to_char[PAD_TOKEN] = "."
id_to_char[MASK_TOKEN] = "_"

def cosine_mask_rate(t, T_max, s=0.008):
    return 1.0 - math.cos(((t / T_max) + s) / (1 + s) * math.pi / 2) ** 2

# 重新声明 RMSNorm, SelfAttention, MLP, TransformerBlock, DiffusionTransformer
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

    def forward(self, x_t, t, T_max=50):
        _, length = x_t.shape
        tok = self.tok_emb(x_t)
        pos = self.pos_emb(torch.arange(length, device=x_t.device))
        t_norm = torch.tensor([[t / float(T_max)]], dtype=torch.float, device=x_t.device)
        t_emb = self.time_mlp(t_norm)
        h = tok + pos + t_emb.unsqueeze(1)
        for block in self.blocks:
            h = block(h)
        h = self.norm_f(h)
        return self.lm_head(h)

def decode(ids):
    return "".join(id_to_char[i.item()] for i in ids).replace(".", "").replace("_", "")


# 实验 C 核心推理函数：支持保存去噪轨迹，支持自定义采样步数和温度

@torch.no_grad()
def sample_and_record_trajectory(model, T_max, temperature, num_samples=5, save_trajectory_path=None):
    model.eval()
    x = torch.full((num_samples, max_len), MASK_TOKEN, dtype=torch.long, device=device)
    
    trajectory_lines = []
    
    for t in range(T_max, 0, -1):
        logits = model(x, t, T_max=T_max)
        probs = F.softmax(logits / temperature, dim=-1)
        flat_probs = probs.view(-1, vocab_size)
        x0_pred = torch.multinomial(flat_probs, 1).view(num_samples, max_len)

        target_rate = cosine_mask_rate(t - 1, T_max) if t > 1 else 0.0
        current_rate = cosine_mask_rate(t, T_max)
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

        # 记录每一步的字符状态（去噪还原轨迹）
        preview_strs = []
        for i in range(num_samples):
            s = "".join(id_to_char[x[i][j].item()] for j in range(max_len))
            preview_strs.append(s.rstrip("."))
        trajectory_lines.append(f"Step {t:03d} | " + " | ".join(preview_strs))

    if save_trajectory_path:
        with open(save_trajectory_path, "w", encoding="utf-8") as f:
            f.write("\n".join(trajectory_lines))
            
    return [decode(x[i]) for i in range(num_samples)]


# 主流程

def main():
    print("  实验 C: 探索逆向采样步数 T 与温度 Temp 对生成质量的影响")
    
    # 1. 载入模型权重
    model = DiffusionTransformer().to(device)
    model_path = "outputs/baseline/model.pt"

    
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"成功加载实验 A 训练好的模型权重: {model_path}")
    
    # 确保保存目录存在
    os.makedirs("outputs/temp_steps", exist_ok=True)
    
    # 记录并导出单个（或前几个）样本的完整去噪还原轨迹
    trajectory_file = "outputs/temp_steps/trajectory.txt"
    sample_and_record_trajectory(model, T_max=20, temperature=0.8, num_samples=3, save_trajectory_path=trajectory_file)
    print(f"去噪还原轨迹已导出至: {trajectory_file}")
    
    # 多温度采样扫频对比
    # 固定 T=20，扫频不同的 Temperature
    temp_sweep_file = "outputs/temp_steps/temp_sweep.txt"
    with open(temp_sweep_file, "w", encoding="utf-8") as f:
        f.write("固定步数 T=20，不同采样温度下的生成结果对比\n\n")
        for temp in [0.2, 0.8, 2.0]:
            f.write(f"--- Temperature: {temp} ---\n")
            names_gen = sample_and_record_trajectory(model, T_max=20, temperature=temp, num_samples=15)
            f.write("  " + ", ".join(names_gen) + "\n\n")
    print(f"温度扫频结果已保存至: {temp_sweep_file}")
    
    # 多采样步数扫频对比
    # 固定 Temp=0.8，扫频不同的逆向步数 T
    steps_sweep_file = "outputs/temp_steps/steps_sweep.txt"
    with open(steps_sweep_file, "w", encoding="utf-8") as f:
        f.write("固定温度 Temp=0.8，不同逆向采样步数 T 下的生成结果对比\n\n")
        for t_val in [5, 20, 50]:
            f.write(f"--- Sampling Steps T: {t_val} ---\n")
            names_gen = sample_and_record_trajectory(model, T_max=t_val, temperature=0.8, num_samples=15)
            f.write("  " + ", ".join(names_gen) + "\n\n")
    print(f"步数扫频结果已保存至: {steps_sweep_file}")
    
    print("\n实验已全部完成")

if __name__ == "__main__":
    main()