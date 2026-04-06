import torch
import torch.nn
from torch.nn import functional as F 
from utilities.config import context, embed_size, BIAS, dropout

class GQA(nn.Module):
    def __init__(self, n_heads: int, head_size: int, n_kv_heads: int):
        super().__init__()
        if n_kv_heads < 1 or n_kv_heads > n_heads or n_heads % n_kv_heads != 0:
            raise ValueError(
                f"need 1 <= n_kv_heads <= n_heads and n_heads % n_kv_heads == 0; "
                f"got n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            )
        self.n_heads = n_heads
        self.head_size = head_size
        self.n_kv_heads = n_kv_heads
        # query heads per kv group
        self.groups = n_heads // n_kv_heads

        self.q_proj = nn.Linear(embed_size, n_heads * head_size, bias=BIAS)
        self.k_proj = nn.Linear(embed_size, n_kv_heads * head_size, bias=BIAS)
        self.v_proj = nn.Linear(embed_size, n_kv_heads * head_size, bias=BIAS)
        self.out_proj = nn.Linear(n_heads * head_size, embed_size, bias=BIAS)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(context, context)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        BS, SL, _ = x.shape  # (BS, SL, embed_size)
        n_heads = self.n_heads
        head_size = self.head_size
        n_kv_heads = self.n_kv_heads
        groups = self.groups

        q = self.q_proj(x)  # (BS, SL, n_heads * head_size)
        k = self.k_proj(x)  # (BS, SL, n_kv_heads * head_size)
        v = self.v_proj(x)  # (BS, SL, n_kv_heads * head_size)

        q = q.view(BS, SL, n_heads, head_size)  # (BS, SL, n_heads, head_size)
        k = k.view(BS, SL, n_kv_heads, head_size)  # (BS, SL, n_kv_heads, head_size)
        v = v.view(BS, SL, n_kv_heads, head_size)  # (BS, SL, n_kv_heads, head_size)

        # batched matmul across all heads in parallel
        q = q.transpose(1, 2)  # (BS, n_heads, SL, head_size)
        k = k.transpose(1, 2)  # (BS, n_kv_heads, SL, head_size)
        v = v.transpose(1, 2)  # (BS, n_kv_heads, SL, head_size)

        # repeat k and v for each group
        k = k.repeat_interleave(groups, dim=1)  # (BS, n_heads, SL, head_size)
        v = v.repeat_interleave(groups, dim=1)  # (BS, n_heads, SL, head_size)

        attention_w = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (BS, n_heads, SL, SL); scale uses head_size
        attention_w = attention_w.masked_fill(self.tril[:SL, :SL] == 0, float("-inf"))
        attention_scores = F.softmax(attention_w, dim=-1)  # (BS, n_heads, SL, SL)
        attention_scores = self.dropout(attention_scores)  # (BS, n_heads, SL, SL)

        out = (attention_scores @ v).transpose(1, 2).contiguous().view(BS, SL, n_heads * head_size)  # (BS, SL, n_heads * head_size)
        out = self.out_proj(out)  # (BS, SL, embed_size)
        out = self.dropout(out)  # (BS, SL, embed_size)
        return out 


        