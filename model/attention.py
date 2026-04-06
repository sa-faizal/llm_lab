import torch
import torch.nn
from torch.nn import functional as F 
from utilities.config import context, embed_size, BIAS, dropout

class AttentionHead(nn.Module):
    def __init__(self, head_size: int):
        super().__init__()
        # head_size = embed_size // n_heads 
        self.queries = nn.Linear(embed_size, head_size, bias=BIAS)
        self.keys = nn.Linear(embed_size, head_size, bias=BIAS)
        self.values = nn.Linear(embed_size, head_size, bias=BIAS)
        # mask out knowledge about future tokens
        self.register_buffer('tril',torch.tril(torch.ones(context,context)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        BS, SL, _ = x.shape  # (BS, SL, embed_size)
        q = self.queries(x)  # (BS, SL, head_size)
        k = self.keys(x)  # (BS, SL, head_size)
        v = self.values(x)  # (BS, SL, head_size)

        attention_w = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (BS, SL, SL); scale uses head_size
        attention_w = attention_w.masked_fill(self.tril[:SL, :SL] == 0, float("-inf"))
        attention_scores = F.softmax(attention_w, dim=-1)  # (BS, SL, SL)
        attention_scores = self.dropout(attention_scores)  # (BS, SL, SL)

        out = attention_scores @ v  # (BS, SL, head_size)
        return out

