import torch
import torch.nn
from torch.nn import functional as F 
from utilities.config import context, embed_size, BIAS, dropout

class MQA(nn.Module):
    def __init__(self, n_heads: int, head_size: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_size = head_size

        self.q_proj = nn.Linear(embed_size, n_heads * head_size, bias=BIAS)
        self.k_proj = nn.Linear(embed_size, head_size, bias=BIAS)
        self.v_proj = nn.Linear(embed_size, head_size, bias=BIAS)
        self.out_proj = nn.Linear(n_heads * head_size, embed_size, bias=BIAS)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(context, context)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        BS, SL, _ = x.shape  # (BS, SL, embed_size)
        n_heads = self.n_heads
        head_size = self.head_size

        q = self.q_proj(x)  # (BS, SL, n_heads * head_size)
        k = self.k_proj(x)  # (BS, SL, head_size) — single KV
        v = self.v_proj(x)  # (BS, SL, head_size)

        q = q.view(BS, SL, n_heads, head_size).transpose(1, 2)  # (BS, n_heads, SL, head_size)
        k = k.unsqueeze(1)  # (BS, 1, SL, head_size); broadcasts over heads
        v = v.unsqueeze(1)  # (BS, 1, SL, head_size)

        attention_w = q @ k.transpose(-2, -1) * head_size**-0.5  # (BS, n_heads, SL, SL)
        attention_w = attention_w.masked_fill(self.tril[:SL, :SL] == 0, float("-inf"))
        attention_scores = F.softmax(attention_w, dim=-1)  # (BS, n_heads, SL, SL)
        attention_scores = self.dropout(attention_scores)

        out = (attention_scores @ v).transpose(1, 2).contiguous().view(BS, SL, n_heads * head_size)  # (BS, SL, n_heads * head_size)
        out = self.out_proj(out)  # (BS, SL, embed_size)
        out = self.dropout(out)
        return out
