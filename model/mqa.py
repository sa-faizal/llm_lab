import torch
import torch.nn
from torch.nn import functional as F 
from utilities.config import context, embed_size, BIAS, dropout

class GQA(nn.Module):
    def __init__(self, n_heads: int, head_size: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_size = head_size

        self.q_proj = nn.Linear(embed_size, n_heads * head_size, bias=BIAS)
        self.k_proj = nn.Linear(embed_size, n_heads * head_size, bias=BIAS)
        self.v_proj = nn.Linear(embed_size, n_heads * head_size, bias=BIAS)
        self.out_proj = nn.Linear(n_heads * head_size, embed_size, bias=BIAS)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(context, context)))