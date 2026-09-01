import torch
import torch.nn as nn
import math


class SingleHeadAttention(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, return_weights=False):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(K.shape[-1])

        attn_weights = torch.softmax(scores, dim=-1)
        output = attn_weights @ V

        if return_weights:
            return output, attn_weights
        return output


def check_shapes(model, x):
    output = model(x)
    assert output.shape == x.shape
    print(f"Shape check     -> input {tuple(x.shape)} == output {tuple(output.shape)} ✅")


def check_softmax_sums(model, x):
    _, attn_weights = model(x, return_weights=True)
    row_sums = attn_weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)
    print("Softmax sums    -> all rows sum to 1.0 ✅")


def check_generalization():
    for dim in [4, 8, 16, 32, 64]:
        m = SingleHeadAttention(dim)
        x = torch.randn(2, 5, dim)
        out = m(x)
        assert out.shape == x.shape
    print("Generalization  -> works for dims [4, 8, 16, 32, 64] ✅")


def check_scaling_effect():
    scores = torch.randn(1, 4, 4) * 50
    unscaled = torch.softmax(scores, dim=-1)
    scaled = torch.softmax(scores / math.sqrt(64), dim=-1)
    print("Scaling effect  -> unscaled max weight:", unscaled.max().item())
    print("                   scaled max weight:  ", scaled.max().item())


def check_qkv_independence(model, x):
    Q, K, V = model.W_q(x), model.W_k(x), model.W_v(x)
    assert not torch.equal(Q, K) and not torch.equal(Q, V) and not torch.equal(K, V)
    print("Q/K/V check     -> all three are independent ✅")


if __name__ == "__main__":
    B, T, C = 2, 4, 8
    x = torch.randn(B, T, C)
    model = SingleHeadAttention(C)

    check_shapes(model, x)
    check_softmax_sums(model, x)
    check_generalization()
    check_scaling_effect()
    check_qkv_independence(model, x)