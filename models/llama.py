"""
Llama-style decoder models such as llama3, qwen2, qwen3, qwen3_moe

Each layer is pre-norm attention then a SwiGLU MLP (or a sparse MoE), with these differences:

    qwen2       bias on the q/k/v projections
    qwen3       RMSNorm on q and k per head before RoPE
    qwen3_moe   qwen3 + SparseMoE feed-forward layers (models/layers.py)
"""

import re
import torch.nn as nn

from models import KVCache
from models import context as ctx
from models.layers import MLP, RMSNorm, SparseMoE, add_rmsnorm, layer_window, \
    make_linear, norm_rope_write_kv, paged_attend, rope_tables, \
        tp_all_reduce, vocab_parallel_embed, vocab_parallel_logits

MODEL_TYPES = ("llama", "qwen2", "qwen3", "qwen3_moe", "mistral")
EXPERT_KEY = re.compile(r"(?P<moe>layers\.\d+\.mlp)\.experts\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight")
FUSED_KEY = re.compile(r"(layers\.\d+\.(?:self_attn|mlp))\.(q_proj|k_proj|v_proj|gate_proj|up_proj)\.(weight|bias)")
FUSED_PARTS = {"q_proj": ("qkv_proj", 0), "k_proj": ("qkv_proj", 1), "v_proj": ("qkv_proj", 2),
               "gate_proj": ("gate_up_proj", 0), "up_proj": ("gate_up_proj", 1)}

def checkpoint_name(key):
    return key.removeprefix("model.")

def is_moe_layer(cfg, i: int) -> bool:
    """
    Return whether decoder layer i uses an MoE feed-forward network.

    if config has num_experts not 0, if layer i is not an mlp (dense) layer
    and does this layer fall on the MoE schedule (for example every 3rd layer
    might be MoE). we do i+1 as layer indices start at 0
    """
    return bool(getattr(cfg, "num_experts", 0)) \
        and i not in (getattr(cfg, "mlp_only_layers", None) or []) \
        and (i + 1) % getattr(cfg, "decoder_sparse_step", 1) == 0

class Attention(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.H = cfg.num_attention_heads
        self.Hkv = cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H

        ### qwen2 hardcodes true, but other models (llama, qwen3) expose attention_bias in config
        qkv_bias = getattr(cfg, "attention_bias", False) or cfg.model_type == "qwen2"

        ### q, k and v in ONE matmul (QKVParallelLinear from vLLM)
        self.qkv_sizes = [self.H * self.D, self.Hkv * self.D, self.Hkv * self.D]
        self.qkv_proj = make_linear(cfg, cfg.hidden_size, sum(self.qkv_sizes), bias=qkv_bias)
        self.o_proj = make_linear(cfg, self.H * self.D, cfg.hidden_size)

        self.qk_norm = cfg.model_type in ("qwen3", "qwen3_moe")  # Qwen3 normalizes q and k per head
        if self.qk_norm:
            self.q_norm = RMSNorm(self.D, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.D, cfg.rms_norm_eps)

        self.layer_idx = layer_idx
        self.window = layer_window(cfg, layer_idx)   # sliding window, None = full attention
        self.kv_cache = None  # [2, num_blocks, block_size, Hkv, D]
        self.kv_group = 0     # which KV layer group's page table addresses it (set by the engine with kv_cache)

    def forward(self, x, cos, sin):
        return self.output(self.attend(*self.project(x, cos, sin)))

    def project(self, x, cos, sin):
        """Everything before the paged attention: q/k/v projection, q/k norm, RoPE"""
        T = x.shape[0] # x is passed in as packed

        # one GEMM, then views into its output (no copies, the kernels take strides)
        q, k, v = self.qkv_proj(x).split(self.qkv_sizes, dim=-1)
        q = q.view(T, self.H, self.D)
        k = k.view(T, self.Hkv, self.D)
        v = v.view(T, self.Hkv, self.D)

        # Qwen3's per-head q/k norm, then RoPE (with the Triton kernels: one fused kernel, which
        # also writes this step's K/V into the cache)
        q, k = norm_rope_write_kv(q, k, v, cos, sin, self.kv_cache,
                                  self.q_norm if self.qk_norm else None, self.k_norm if self.qk_norm else None,
                                  kv_group=self.kv_group)
        return q, k, v

    def output(self, out):
        """Everything after the paged attention: o_proj (+ the tensor-parallel all-reduce)"""
        # row parallel: under tensor parallelism each GPU only has its own heads' share
        return tp_all_reduce(self.o_proj(out.reshape(out.shape[0], -1)))

    def attend(self, q, k, v):
        """The paged part of attention: this step's K/V into the cache, then attend (models/layers.py)"""
        return paged_attend(q, k, v, self.kv_cache, self.window, self.kv_group)

class DecoderLayer(nn.Module):
    def __init__(self, cfg, i):
        super().__init__()
        self.self_attn = Attention(cfg, i)
        self.mlp = SparseMoE(cfg) if is_moe_layer(cfg, i) else MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    """
    The residual stream travels as two tensors, (x, residual), the stream being
    residual + x: the add is folded into the next norm. Why, from the fused kernels:

        Our RMSNorm triton kernel optionally allows us to fuse the residual connection. What 
        that means is we see that self.post_attention_layernorm for example applies to 

            norm2(residual + attn_out)

        Now this would incur two kernel launches, one for the sum, one for the norm. A cheaper
        fused op would be:

            residual: B x T x E
            attn_out: B x T x E

            each triton thread loads both a row of residual and a row of attn_out, do the sum
            right there and then norm that row, basically the idea of fusing our operations!
 
        Now above the norm operation above:


            LAYER 1:

            input: x0
            norm1: rmsnorm1(input)
            attn_out: attention(norm1)
            residual1: input + attn_out

            norm2: rmsnorm2(residual1)
            mlp_out: mlp(norm2)
            residual2: residual1 + mlp_out

            LAYER 2:
                        
            input: residual2
            norm1: rmsnorm1(input)
            attn_out: attention(norm1)
            residual1: residual2 + attn_out

            norm2: rmsnorm2(residual1)
            mlp_out: mlp(norm2)
            residual2: residual1 + mlp_out


        So we can easily fuse:

            residual1: x0 + attn_out
            norm2: rmsnorm2(residual1)

            into

            residual1, norm2 = fusedrmsnorm2(x0, attn_out)

            
        The challenge is rmsnorm1 in the next layer. Notice that the input to rnsnorm1 in layer 2 is
        residual2, which was residual1 + mlp_out. To fuse it in the rms norm we must
        then pass both the residual1 AND the mlp_out from the previous transformer block
        to the next and then compute:

        LAYER 2:
                                
        input: residual1, mlp_out
        residual_2, norm1 = fusedrmsnorm1(residual1, mlp_out)

    The plain torch path uses the same (x, residual) convention, just with an
    ordinary add before each norm (add_rmsnorm does one or the other)
    """

    def forward(self, x, residual, cos, sin):
        """(x, residual) -> (x, residual) for the next layer. residual=None for the first layer"""
        h, residual = add_rmsnorm(self.input_layernorm, x, residual)
        h, residual = add_rmsnorm(self.post_attention_layernorm, self.self_attn(h, cos, sin), residual)
        return self.mlp(h), residual

class Model(nn.Module):
    """Llama style models"""

    def __init__(self, cfg, max_position: int):
        super().__init__()

        self.cfg = cfg

        # Under tensor parallel, each GPU only stores its slice of the embedding table
        # just like lm_head later. We can split and then all reduce after
        self.embed_tokens = nn.Embedding(-(-cfg.vocab_size // ctx.TP_SIZE), cfg.hidden_size)

        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.tie = getattr(cfg, "tie_word_embeddings", False)

        if not self.tie:
            ### If the weights arent tied we need a separate lm head (typical for larger models)
            ### Also if tensor parallel, each worker will be responsible for a part of the 
            ### vocabulary (otherwise the full load only falls on rank 0) 
            per_rank_output = -(-cfg.vocab_size // ctx.TP_SIZE) # ceiling division
            self.lm_head = make_linear(cfg, cfg.hidden_size, per_rank_output)

        # RoPE table indexed by absolute position
        cos, sin = rope_tables(cfg, max_position)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def cache_spec(self):
        """
        What cache each layer needs, as (module path, spec): the engine allocates each one and
        sets it as that module's .kv_cache. Every layer here is attention with the same shape
        """
        return [(f"layers.{i}.self_attn", KVCache(layer.self_attn.H, layer.self_attn.Hkv, layer.self_attn.D,
                                                  layer.self_attn.window))
                for i, layer in enumerate(self.layers)]

    def embed(self, input_ids):
        """token ids -> embeddings (each GPU holds a slice of the table under tensor parallel)"""
        return vocab_parallel_embed(self.embed_tokens, input_ids)

    def forward(self, input_ids, positions):
        cos, sin = self.cos[positions], self.sin[positions]
        x, residual = self.embed(input_ids), None
        for layer in self.layers:
            x, residual = layer(x, residual, cos, sin)
        return add_rmsnorm(self.norm, x, residual)[0]     # the last residual add + final norm

    def logits(self, hidden):
        """hidden states -> logits over the whole vocabulary (lm_head, or the tied embedding table)"""
        return vocab_parallel_logits(
            hidden, self.embed_tokens, None if self.tie else self.lm_head, self.cfg.vocab_size
        )
