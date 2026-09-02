import torch
import torch.nn as nn
import math


class CausalSingleHeadAttention(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, return_weights=False):
        B, T, C = x.shape
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(K.shape[-1])   # (B, T, T)

        mask = torch.tril(torch.ones(T, T, device=x.device)).bool()  # (T, T)
        scores = scores.masked_fill(~mask, float('-inf'))

        attn_weights = torch.softmax(scores, dim=-1)
        output = attn_weights @ V
        return (output, attn_weights) if return_weights else output


torch.manual_seed(42)
B, T, C = 2, 5, 8
x = torch.randn(B, T, C)
model = CausalSingleHeadAttention(C)

print(f"PART 2 CHECKS (B={B}, T={T}, C={C})")
print("-" * 45)

# 1. Mask pattern
mask = torch.tril(torch.ones(T, T)).bool()
print("1. Mask pattern (1=allowed, 0=blocked):")
print(mask.int().numpy())

# 2. Softmax rows sum to 1
output, attn_weights = model(x, return_weights=True)
row_sums = attn_weights.sum(dim=-1)
ok = torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)
print(f"\n2. Softmax sums  : {row_sums[0].detach().numpy()}", "✅" if ok else "❌")

# 3. Upper triangle is exactly 0
print("3. Attn matrix (batch 0), upper triangle must be 0:")
print(attn_weights[0].detach().numpy().round(4))

# 4. Causality: output[i] unaffected by future tokens
x_short = x[:, :3, :]
out_short = model(x_short)
out_long = model(x)
match = torch.allclose(out_short, out_long[:, :3, :], atol=1e-5)
print(f"\n4. Causality     : output[:3] same regardless of future tokens ->", "✅" if match else "❌")

# 5. Why -inf and not 0
raw_scores = torch.tensor([2.0, 5.0, -1.0, 3.0])
masked_with_zero = raw_scores.clone(); masked_with_zero[-1] = 0.0
masked_with_neginf = raw_scores.clone(); masked_with_neginf[-1] = float('-inf')
print(f"\n5. Mask value    : softmax w/ 0    = {torch.softmax(masked_with_zero, dim=-1).numpy().round(4)}")
print(f"                   softmax w/ -inf = {torch.softmax(masked_with_neginf, dim=-1).numpy().round(4)}")