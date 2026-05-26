import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
import math

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 基础模型与词表配置
max_len = 16
n_embd = 64
n_head = 4
n_layer = 4
T = 50

script_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(script_dir, "data/names.txt"), "r") as f:
    names = [line.strip().lower() for line in f if line.strip()]

chars = sorted(set("".join(names)))
PAD_TOKEN = len(chars)
MASK_TOKEN = len(chars) + 1
vocab_size = len(chars) + 2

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

    def forward(self, x_t, t):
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

def cosine_mask_rate(t, T_max, s=0.008):
    return 1.0 - math.cos(((t / T_max) + s) / (1 + s) * math.pi / 2) ** 2

@torch.no_grad()
def generate_and_calculate_entropy(model):
    model.eval()
    x = torch.full((1, max_len), MASK_TOKEN, dtype=torch.long, device=device)
    
    entropy_grid = np.zeros((T, max_len)) 
    
    for t in range(T, 0, -1):
        logits = model(x, t)
        probs = F.softmax(logits, dim=-1)
        
        entropy = -torch.sum(probs * torch.log(probs + 1e-12), dim=-1).squeeze(0)
        
        # 将 t=1 放在索引 0，t=50 放在索引 49，自然对应图像的底部到顶部
        entropy_grid[t - 1, :] = entropy.cpu().numpy()

        flat_probs = probs.view(-1, vocab_size)
        x0_pred = torch.multinomial(flat_probs, 1).view(1, max_len)
        target_rate = cosine_mask_rate(t - 1, T) if t > 1 else 0.0
        current_rate = cosine_mask_rate(t, T)
        is_masked = x == MASK_TOKEN

        if target_rate > 0 and current_rate > 0:
            max_probs, _ = probs.max(dim=-1)
            max_probs[~is_masked] = float("inf")
            masked_pos = is_masked[0].nonzero(as_tuple=True)[0]
            if len(masked_pos) > 0:
                conf = max_probs[0][masked_pos]
                sorted_idx = conf.argsort()
                n_keep = int(len(masked_pos) * target_rate / max(current_rate, 1e-8))
                n_keep = min(n_keep, len(masked_pos))
                unmask_idx = masked_pos[sorted_idx[n_keep:]]
                x[0, unmask_idx] = x0_pred[0, unmask_idx]
        else:
            x[is_masked] = x0_pred[is_masked]
            
    return entropy_grid

def main():
    model = DiffusionTransformer().to(device)
    model.load_state_dict(torch.load("outputs/baseline/model.pt", map_location=device))
    
    print("正在追踪采样过程中的概率流动与熵塌缩...")
    entropy_grid = generate_and_calculate_entropy(model)
    
    plt.figure(figsize=(8, 6))
    

    plt.imshow(
        entropy_grid, 
        origin='lower', 
        extent=[-0.5, max_len - 0.5, 0.5, T + 0.5], 
        cmap='plasma', 
        aspect='auto'
    )
    
    cbar = plt.colorbar(pad=0.03)
    cbar.set_label('Shannon Entropy (uncertainty)', fontsize=10, fontweight='bold')
    
    plt.xticks(range(max_len), fontsize=9)
    plt.yticks(range(5, T + 1, 5), fontsize=9)
    

    plt.xlabel('Character Index (0 to 15)', fontsize=11, fontweight='bold', labelpad=10)
    plt.ylabel('Reverse Diffusion Step t (1 to T)', fontsize=11, fontweight='bold', labelpad=10)
    plt.title('Visualization of Entropy Collapse in Reverse Diffusion Process', fontsize=12, fontweight='bold', pad=15)
    
    plt.grid(True, which='both', color='white', linestyle='-', linewidth=0.5, alpha=0.15)
    
    output_path = "outputs/entropy_collapse.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n[SUCCESS] 学术优化版香农熵热力图已成功保存至: {output_path}")

if __name__ == "__main__":
    main()