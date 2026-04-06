import torch.nn as nn
from utilities.config import embed_size, head_size
from model.gqa import GQA
from model.mqa import MQA
from model.transformer import ForwardLayer, MultiHead

class Block(nn.Module):
    def __init__(self, n_heads: int, attention_type: str, n_kv_heads: int):
        super().__init__()

        if attention_type == 'mha':
            self.mh_attn = MultiHead(n_heads, head_size)
        elif attention_type == 'gqa':
            self.mh_attn = GQA(n_heads, head_size, n_kv_heads)
        elif attention_type == 'mqa':
            self.mh_attn = MQA(n_heads, head_size)
        else:
            raise ValueError(f"Invalid attention type: {attention_type}")

        self.ff = ForwardLayer(embed_size)
        self.ln1 = nn.LayerNorm(embed_size)
        self.ln2 = nn.LayerNorm(embed_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # communication
        x = x + self.mh_attn(self.ln1(x))
        # computation
        x = x + self.ff(self.ln2(x))
        return x