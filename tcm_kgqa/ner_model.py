"""Imported only by explicit local training/inference."""
import math
import torch
from torch import nn

class GlobalPointer(nn.Module):
    def __init__(self, hidden_size, labels, head_size=64):
        super().__init__()
        if head_size % 2:
            raise ValueError("head_size must be even")
        self.labels, self.head_size = labels, head_size
        self.projection = nn.Linear(hidden_size, labels * head_size * 2)

    def forward(self, hidden, attention_mask):
        batch, length, _ = hidden.shape
        x = self.projection(hidden).reshape(batch, length, self.labels, 2*self.head_size)
        q, k = x[..., :self.head_size], x[..., self.head_size:]
        pos = torch.arange(length, device=hidden.device).float()
        inv = 10000 ** (-torch.arange(0, self.head_size, 2, device=hidden.device).float()
                       / self.head_size)
        angles = pos[:, None] * inv[None, :]
        sin = angles.sin().repeat_interleave(2, -1)[None, :, None, :]
        cos = angles.cos().repeat_interleave(2, -1)[None, :, None, :]
        def rope(value):
            rotated = torch.stack((-value[..., 1::2], value[..., ::2]), -1).flatten(-2)
            return value*cos + rotated*sin
        scores = torch.einsum("bmhd,bnhd->bhmn", rope(q), rope(k)) / math.sqrt(self.head_size)
        valid = attention_mask.bool()
        pair = valid[:, None, :, None] & valid[:, None, None, :]
        upper = torch.ones(length, length, device=hidden.device, dtype=torch.bool).triu()
        return scores.masked_fill(~(pair & upper[None, None]), -1e4)

def multilabel_loss(logits, targets):
    logits, targets = logits.float().flatten(2), targets.float().flatten(2)
    signed = (1 - 2*targets) * logits
    negative = signed - targets * 1e12
    positive = signed - (1-targets) * 1e12
    zeros = torch.zeros_like(signed[..., :1])
    return (torch.logsumexp(torch.cat((negative, zeros), -1), -1)
            + torch.logsumexp(torch.cat((positive, zeros), -1), -1)).mean()

class NerModel(nn.Module):
    def __init__(self, encoder, labels, head_size=64):
        super().__init__()
        self.encoder = encoder
        self.pointer = GlobalPointer(encoder.config.hidden_size, labels, head_size)

    def forward(self, **inputs):
        hidden = self.encoder(**inputs).last_hidden_state
        return self.pointer(hidden, inputs["attention_mask"])
