import torch
import torch.nn as nn
import math


class MultiHeadCausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, tied_qkv=False):
        super().__init__()
        assert embed_dim % num_heads == 0, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.tied_qkv = tied_qkv

        if tied_qkv:
            # WEIGHT TYING: one combined layer produces Q, K, V together
            self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim)
        else:
            # Default: three separate learned projections
            self.W_q = nn.Linear(embed_dim, embed_dim)
            self.W_k = nn.Linear(embed_dim, embed_dim)
            self.W_v = nn.Linear(embed_dim, embed_dim)

        self.W_o = nn.Linear(embed_dim, embed_dim)

    def project_qkv(self, x):
        # WEIGHT TYING: if tied_qkv=True, one Linear(C,3C) call produces Q,K,V
        # together and we split its output into 3 equal chunks -- fewer separate
        # matrix multiplies, mathematically equivalent to 3 separate layers.
        if self.tied_qkv:
            qkv = self.W_qkv(x)                          # (B, T, 3*C)
            return qkv.split(self.embed_dim, dim=-1)      # each (B, T, C)
        return self.W_q(x), self.W_k(x), self.W_v(x)

    def split_heads(self, x, B, T):
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, kv_cache=None, return_weights=False):
        B, T_new, C = x.shape

        Q, K_new, V_new = self.project_qkv(x)
        Q = self.split_heads(Q, B, T_new)
        K_new = self.split_heads(K_new, B, T_new)
        V_new = self.split_heads(V_new, B, T_new)

        # KV-CACHING: if a cache was passed in, append this step's new K/V onto
        # it instead of recomputing K/V for tokens already processed earlier --
        # this is what turns per-step generation cost from O(N^2) into O(N).
        if kv_cache is not None:
            K_cache, V_cache = kv_cache
            K = torch.cat([K_cache, K_new], dim=2)   # dim=2 is the sequence axis
            V = torch.cat([V_cache, V_new], dim=2)
        else:
            K, V = K_new, V_new                      # no cache: normal full-sequence pass

        T_cache = K.shape[2] - T_new   # how many tokens were already cached before this call
        T_total = K.shape[2]           # total tokens visible now (cached + new)

        # Causal mask in ABSOLUTE positions so this SAME code handles both
        # cases: a fresh full sequence (T_cache=0 -> normal triangular mask)
        # and one new cached token attending to everything seen so far.

        query_pos = torch.arange(T_cache, T_total, device=x.device).unsqueeze(1)
        key_pos = torch.arange(T_total, device=x.device).unsqueeze(0)
        mask = (key_pos <= query_pos)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask, float('-inf'))
        attn_weights = torch.softmax(scores, dim=-1)

        out = (attn_weights @ V).transpose(1, 2).contiguous().view(B, T_new, C)
        out = self.W_o(out)

        new_cache = (K, V)
        if return_weights:
            return out, new_cache, attn_weights
        return out, new_cache


# Check Requirements

def check_fails_loudly_on_invalid_config():
    try:
        MultiHeadCausalSelfAttention(embed_dim=10, num_heads=3)
        print("Fails loudly        -> ❌ did not raise")
    except AssertionError as e:
        print(f"Fails loudly        -> ✅ raised: {e}")
    MultiHeadCausalSelfAttention(embed_dim=12, num_heads=3)
    print("Valid config        -> embed_dim=12, num_heads=3 constructs without error ✅")


def check_head_independence(embed_dim, num_heads, x):
    model = MultiHeadCausalSelfAttention(embed_dim, num_heads)
    head_dim = embed_dim // num_heads
    B, T, C = x.shape

    Q = model.split_heads(model.W_q(x), B, T)
    K = model.split_heads(model.W_k(x), B, T)
    V = model.split_heads(model.W_v(x), B, T)
    mask = torch.tril(torch.ones(T, T)).bool()
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(head_dim)
    scores = scores.masked_fill(~mask, float('-inf'))
    output_before = torch.softmax(scores, dim=-1) @ V

    with torch.no_grad():
        model.W_q.weight[:head_dim, :] += 5.0

    Q = model.split_heads(model.W_q(x), B, T)
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(head_dim)
    scores = scores.masked_fill(~mask, float('-inf'))
    output_after = torch.softmax(scores, dim=-1) @ V

    head0_changed = not torch.allclose(output_before[:, 0], output_after[:, 0], atol=1e-4)
    others_unchanged = all(
        torch.allclose(output_before[:, h], output_after[:, h], atol=1e-4)
        for h in range(1, num_heads)
    )
    print(f"Head independence   -> head 0 changed: {head0_changed}, other heads unchanged: {others_unchanged}")
    assert head0_changed and others_unchanged
    print("                       -> confirms heads don't leak into each other ✅")


def check_output_shape_matches_input(model, x):
    out, _ = model(x, kv_cache=None)
    assert out.shape == x.shape
    print(f"Output shape        -> input {tuple(x.shape)} == output {tuple(out.shape)} ✅")


def check_reshape_order_matters(embed_dim, num_heads, x):
    B, T, C = x.shape
    head_dim = embed_dim // num_heads
    Q_proj = torch.arange(B * T * C, dtype=torch.float32).reshape(B, T, C)

    correct = Q_proj.view(B, T, num_heads, head_dim).transpose(1, 2)
    wrong = Q_proj.view(B, num_heads, T, head_dim)

    print(f"Reshape danger      -> same target shape? {tuple(correct.shape) == tuple(wrong.shape)}")
    print(f"                       correct[head=0, token=1]: {correct[0,0,1].tolist()}  (true token-1 data)")
    print(f"                       wrong[head=0, token=1]  : {wrong[0,0,1].tolist()}  (scrambled data)")
    same_values = torch.equal(wrong, correct)
    assert not same_values
    print("                       -> WRONG grabbed values from a different token's slice ✅")


# KV-Caching and Weight Tying 

def demo_kv_caching(embed_dim, num_heads, seq_len):
    model = MultiHeadCausalSelfAttention(embed_dim, num_heads)
    x = torch.randn(1, seq_len, embed_dim)

    cache = None
    for t in range(seq_len):
        x_t = x[:, t:t + 1, :]              # feed one new token at a time
        out_t, cache = model(x_t, kv_cache=cache)   # cache grows by 1 step each call
    print(f"KV-caching demo     -> processed {seq_len} tokens incrementally, "
          f"final cache length={cache[0].shape[2]}")


def demo_weight_tying(embed_dim, num_heads, seq_len):
    tied_model = MultiHeadCausalSelfAttention(embed_dim, num_heads, tied_qkv=True)  # 1 combined W_qkv layer instead of 3
    x = torch.randn(2, seq_len, embed_dim)
    out, _ = tied_model(x, kv_cache=None)
    print(f"Weight tying demo   -> tied_qkv=True output shape={tuple(out.shape)}")


if __name__ == "__main__":
    torch.manual_seed(42)
    embed_dim, num_heads = 8, 2
    B, T = 2, 5
    x = torch.randn(B, T, embed_dim)
    model = MultiHeadCausalSelfAttention(embed_dim, num_heads)  

    print("MULTI-HEAD ATTENTION")
    print("-" * 55)
    check_fails_loudly_on_invalid_config()
    check_head_independence(embed_dim, num_heads, x)
    check_output_shape_matches_input(model, x)
    check_reshape_order_matters(embed_dim, num_heads, x)

    print("\n KV-Caching and Weight Tying (usage demo)")
    print("-" * 55)
    demo_kv_caching(16, 4, seq_len=6)
    demo_weight_tying(16, 4, seq_len=6)