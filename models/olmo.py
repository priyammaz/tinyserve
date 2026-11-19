"""
OLMo 2/3 (allenai) model. This is basically Llama with two small differences:

1) Post norm

    Llama:   x = x + attn(norm1(x))          OLMo 2:   x = x + norm1(attn(x))
             x = x + mlp(norm2(x))                     x = x + norm2(mlp(x))

2) q/k norm over the whole projection, not per head      

Olmo3 also adds sliding windows (3 of every 4 layers), and RoPE with YaRN extension
"""

import re

import torch
import torch.nn as nn

from models import KVCache
from models import context as ctx
from models.layers import COLUMN_PARALLEL as LLAMA_COLUMN_PARALLEL, MLP, \
    RMSNorm, layer_window, make_linear, norm_rope_write_kv, paged_attend, \
        rope_tables, tk, tp_all_reduce, vocab_parallel_embed, vocab_parallel_logits

MODEL_TYPES = ("olmo2", "olmo3")

EXPERT_KEY = None
FUSED_KEY = re.compile(r"(layers\.\d+\.(?:self_attn|mlp))\.(q_proj|k_proj|v_proj|gate_proj|up_proj)\.(weight|bias)")
FUSED_PARTS = {"q_proj": ("qkv_proj", 0), "k_proj": ("qkv_proj", 1), "v_proj": ("qkv_proj", 2),
               "gate_proj": ("gate_up_proj", 0), "up_proj": ("gate_up_proj", 1)}

# q/k norm spans all heads, each gpu has its own slice of the heads, which means we need to do an all gather
# for correctness here!
COLUMN_PARALLEL = LLAMA_COLUMN_PARALLEL + ("q_norm", "k_norm")

def checkpoint_name(key: str):
    return key.removeprefix("model.")

def full_width_rmsnorm(x: torch.Tensor, norm: RMSNorm):
    """
    RMSNorm of each row of x [T, width] over the WHOLE width (all heads together)
    which is why we do an additionall all-reduce
    """
    xf = x.float()
    mean_sq = xf.pow(2).mean(-1, keepdim=True)
    if ctx.TP_SIZE > 1:
        mean_sq = tp_all_reduce(mean_sq) / ctx.TP_SIZE     # same width on every GPU: mean of means
    return (xf * torch.rsqrt(mean_sq + norm.eps) * norm.weight.float()).to(x.dtype)

def rmsnorm(norm: RMSNorm, x: torch.Tensor):
    """norm(x): the Triton kernel, or the torch reference"""
    return tk.rmsnorm(x, norm.weight, norm.eps) if ctx.TRITON_KERNELS else norm(x)

def layer_type(cfg, i: int):
    """"sliding_attention" or "full_attention": OLMo 3's config lists them, OLMo 2 has only full ones"""
    layer_types = getattr(cfg, "layer_types", None)
    return layer_types[i] if layer_types is not None else "full_attention"

class Attention(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.H = cfg.num_attention_heads
        self.Hkv = cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H

        ### q, k and v in ONE matmul, as in models/llama.py
        self.qkv_sizes = [self.H * self.D, self.Hkv * self.D, self.Hkv * self.D]
        self.qkv_proj = make_linear(cfg, cfg.hidden_size, sum(self.qkv_sizes), bias=cfg.attention_bias)
        self.o_proj = make_linear(cfg, self.H * self.D, cfg.hidden_size, bias=cfg.attention_bias)

        ### q / k norm over all (of this GPU's) heads at once, not per head
        self.q_norm = RMSNorm(self.H * self.D, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.Hkv * self.D, cfg.rms_norm_eps)

        self.window = layer_window(cfg, layer_idx)   # sliding window, None = full attention
        self.kv_cache = None  # [2, num_blocks, block_size, Hkv, D]
        self.kv_group = 0     # which KV layer group's page table addresses it (set by the engine with kv_cache)

    def forward(self, x, cos, sin):
        T = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.qkv_sizes, dim=-1)

        # the full-width norms first (they need all of q / k's row, so not in the fused kernel) ...
        q = full_width_rmsnorm(q, self.q_norm).view(T, self.H, self.D)
        k = full_width_rmsnorm(k, self.k_norm).view(T, self.Hkv, self.D)
        v = v.view(T, self.Hkv, self.D)

        # then RoPE (+ the K/V cache write, fused) and the paged attention, like every model
        q, k = norm_rope_write_kv(q, k, v, cos, sin, self.kv_cache, kv_group=self.kv_group)
        out = paged_attend(q, k, v, self.kv_cache, self.window, self.kv_group)

        # row parallel: under tensor parallelism each GPU only has its own heads' share
        return tp_all_reduce(self.o_proj(out.reshape(T, -1)))
    
class DecoderLayer(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        self.layer_type = layer_type(cfg, i)     # which RoPE table this layer uses
        self.self_attn = Attention(cfg, i)
        self.mlp = MLP(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin):
        """post-norm: each block's output is normalized, then added to the residual stream x"""
        x = x + rmsnorm(self.post_attention_layernorm, self.self_attn(x, cos, sin))
        return x + rmsnorm(self.post_feedforward_layernorm, self.mlp(x))

class Model(nn.Module):
    """OLMo 2 / OLMo 3"""
    def __init__(self, cfg, max_position: int):
        super().__init__()
        self.cfg = cfg

        # Under tensor parallel each GPU stores only its slice of the vocabulary (embedding and lm_head)
        self.embed_tokens = nn.Embedding(-(-cfg.vocab_size // ctx.TP_SIZE), cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.tie = getattr(cfg, "tie_word_embeddings", False)
        if not self.tie:
            self.lm_head = make_linear(cfg, cfg.hidden_size, -(-cfg.vocab_size // ctx.TP_SIZE))

        # RoPE tables indexed by absolute position, one per layer type (OLMo 2: just full_attention).
        self.rope_types = sorted({layer.layer_type for layer in self.layers})
        for t in self.rope_types:
            cos, sin = rope_tables(cfg, max_position, t)
            self.register_buffer(f"cos_{t}", cos, persistent=False)
            self.register_buffer(f"sin_{t}", sin, persistent=False)

    def cache_spec(self):
        """every layer is attention: (module path, its KV cache) for the engine to allocate"""
        return [(f"layers.{i}.self_attn", KVCache(layer.self_attn.H, layer.self_attn.Hkv, layer.self_attn.D,
                                                  layer.self_attn.window))
                for i, layer in enumerate(self.layers)]

    def embed(self, input_ids):
        return vocab_parallel_embed(self.embed_tokens, input_ids)

    def forward(self, input_ids, positions):
        # this step's rows of each RoPE table, looked up once and shared by the layers of that type
        rope = {t: (getattr(self, f"cos_{t}")[positions], getattr(self, f"sin_{t}")[positions])
                for t in self.rope_types}
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x, *rope[layer.layer_type])
        return rmsnorm(self.norm, x)

    def logits(self, hidden):
        return vocab_parallel_logits(hidden, self.embed_tokens, None if self.tie else self.lm_head,
                                     self.cfg.vocab_size)
