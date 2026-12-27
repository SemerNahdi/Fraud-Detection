"""Faster drop-in versions of the two slowest parts of DeBERTa. The parameters do not change.

Attention: the library projects all 512 relative positions in every layer and copies them for
every row of the batch. A text of N tokens can only use the positions within N of each other, and
all rows share them. The outputs are the same up to rounding.

Dropout, on the CPU only: PyTorch draws its masks on one core, which took a third of a training
step. Here one draw from PyTorch's generator seeds a much faster one, so the masks still depend
only on the training seed, and a resumed run draws the same ones.
"""

import math

import numpy as np
import torch
from torch import nn
from transformers.models.deberta_v2.modeling_deberta_v2 import DisentangledSelfAttention

_LANE = 1 << 16  # masks are drawn as 16-bit numbers


def accelerate(model: nn.Module, device: torch.device) -> nn.Module:
    """Switch the modules of ``model`` to the fast versions, in place."""
    for module in model.modules():
        if type(module) is DisentangledSelfAttention and _supported(module):
            module.__class__ = _FastAttention
        elif type(module) is nn.Dropout and device.type == "cpu":
            module.__class__ = _FastDropout
    return model


def _supported(module: DisentangledSelfAttention) -> bool:
    """DeBERTa-v3. Any other attention keeps the library's code."""
    return (
        module.relative_attention
        and module.share_att_key
        and module.position_buckets > 0
        and set(module.pos_att_type) == {"c2p", "p2c"}
    )


class _FastDropout(nn.Dropout):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0 or self.p == 1:
            return super().forward(x)
        generator = np.random.Generator(np.random.SFC64(int(torch.randint(2**62, ()))))
        lanes = generator.integers(0, 2**64, -(-x.numel() // 4), np.uint64).view(np.uint16)
        dropped = round(self.p * _LANE)
        keep = torch.from_numpy(lanes[: x.numel()] >= dropped).view(x.shape)
        return x * keep.to(x.dtype).mul_(_LANE / (_LANE - dropped))


class _FastAttention(DisentangledSelfAttention):
    def forward(
        self,
        hidden_states,
        attention_mask,
        output_attentions=False,
        query_states=None,
        relative_pos=None,
        rel_embeddings=None,
    ):
        if query_states is None:
            query_states = hidden_states
        batch, length, _ = hidden_states.shape
        # The encoder computed relative_pos for this length: [1, length, length].
        buckets = relative_pos.reshape(length, length)
        reach = int(buckets[-1, 0])  # the bucket of the two tokens furthest apart
        middle = self.pos_ebd_size
        first, last = max(0, middle - reach), min(2 * middle - 1, middle + reach)
        positions = self.pos_dropout(rel_embeddings[first : last + 1])
        index = (buckets + middle).clamp(0, 2 * middle - 1) - first

        query = self._heads(self.query_proj(query_states))
        key = self._heads(self.key_proj(hidden_states))
        value = self._heads(self.value_proj(hidden_states))
        position_query = self._heads(self.query_proj(positions).unsqueeze(0))
        position_key = self._heads(self.key_proj(positions).unsqueeze(0))

        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores + self._relative(query, position_key, index)
        scores = scores + self._relative(key, position_query, index.T).transpose(-1, -2)
        scores = scores / math.sqrt(3 * self.attention_head_size)
        scores = scores.masked_fill(~attention_mask.bool(), torch.finfo(scores.dtype).min)
        probabilities = self.dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(probabilities, value).transpose(1, 2).reshape(batch, length, -1)
        return context, (probabilities if output_attentions else None)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, length, hidden] -> [batch, heads, length, head size]"""
        return x.view(*x.shape[:2], self.num_attention_heads, -1).transpose(1, 2)

    def _relative(self, content, position, index) -> torch.Tensor:
        """Scores of every token against the position of every other token."""
        batch, heads, length, size = content.shape
        # All rows use the same positions, so one product per head covers the whole batch.
        flat = content.transpose(0, 1).reshape(heads, batch * length, size)
        scores = torch.bmm(flat, position[0].transpose(-1, -2))
        scores = scores.view(heads, batch, length, -1).transpose(0, 1)
        return scores.gather(-1, index.expand(batch, heads, length, length))
