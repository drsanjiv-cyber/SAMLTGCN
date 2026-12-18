import torch
import torch.nn as nn
from transformers import AutoModel


class GraphConvLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        propagated = torch.bmm(norm_adj, x)
        out = self.linear(propagated)
        return self.dropout(self.act(out))


class SAMTGCN(nn.Module):
    """
    Syntactic-Aware Multi-Task Graph Convolutional Network for joint
    Aspect Term Extraction (ATE) and Sentiment Polarity Classification (SPC).
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        hidden_dim: int = 256,
        num_ate_labels: int = 3,
        num_spc_labels: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        enc_dim = self.encoder.config.hidden_size

        self.proj = nn.Linear(enc_dim, hidden_dim)
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.gcn1 = GraphConvLayer(hidden_dim, dropout=dropout)
        self.gcn2 = GraphConvLayer(hidden_dim, dropout=dropout)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

        self.ate_head = nn.Linear(hidden_dim, num_ate_labels)
        self.spc_head = nn.Linear(hidden_dim, num_spc_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        norm_adj: torch.Tensor,
        aspect_mask: torch.Tensor,
    ):
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.proj(enc_out)
        lstm_out, _ = self.bilstm(h)

        g = self.gcn1(lstm_out, norm_adj)
        g = self.gcn2(g, norm_adj)

        attn_out, _ = self.attn(g, g, g, key_padding_mask=(attention_mask == 0))
        fused = self.norm(lstm_out + g + attn_out)

        ate_logits = self.ate_head(fused)

        weights = aspect_mask.unsqueeze(-1).float()
        pooled_aspect = (fused * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        spc_logits = self.spc_head(pooled_aspect)

        return ate_logits, spc_logits
