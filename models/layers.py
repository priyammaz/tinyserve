"""
Building blocks shared by most models in one place
"""
import copy
import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from models import context as ctx

try:
    import tinykernels as tk
    import tinyquant as tq
except Exception:      
    tk = tq = None

# this is the naming scheme for most huggingface models
COLUMN_PARALLEL = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
ROW_PARALLEL = ("o_proj", "down_proj")

def load_shard(
        fh, 
        key: str, 
        rank: int, 
        tp: int,
        column: tuple = COLUMN_PARALLEL, 
        row: tuple = ROW_PARALLEL
):
    """
    read only this rank's slice of a checkpoint tensor (get_slice avoids
    loading the whole thing). Weights are [out_features, in_features]
    
    fh is the file handle that comes from:
    
    with safe_open("model.safetensors", framework="pt", device="cpu") as fh:
        weight = load_shard(fh, "model.layers.0.self_attn.q_proj.weight", rank=0, tp=2)

    which runs on CPU. But when loading into the GPU we only want to load the shard
    we care about or we risk OOM
    """

    ### If we just have 1 gpu then nothing to really do here, return ###
    if tp == 1:
        # .get_tensor() loads the entire tensor into a PyTorch tensor.
        return fh.get_tensor(key)

    ### get_slice() lets us read a only a part of the tensors (it is a lazy slide handle) ###
    sl = fh.get_slice(key)

    ### Get the shape of that tensor ###
    shape = sl.get_shape()

    ### If it is column prallel we split along dimension 0 ###
    ### basically our weights are (M x N), if tp=2, we have two separate (M/2 x N) ###
    ### and this is splitting on the output dim of our matmul (as we transpose before matmul)
    if any(p in key for p in column):                   # weight and bias: split outputs
        n = shape[0] // tp
        return sl[rank * n:(rank + 1) * n]
    
    ### If we are row parallel we split on the second dimension ###
    if any(p in key for p in row):

        ### Bias is added after the all reduce, the bug here would be if every worker added the 
        ### bias. If we have two workers we would add the bias twice! So instead we just ensure that
        ### only rank 0 adds the bias, everything else just adds 0
        if key.endswith("bias"):                        
            t = sl[:]
            return t if rank == 0 else torch.zeros_like(t)

        ### Otherwise slice and return 
        n = shape[1] // tp                             
        return sl[:, rank * n:(rank + 1) * n]

    ### all other parameters are replicated
    return sl[:]      

def tp_all_reduce(x: torch.Tensor):
    """
    Sum row-parallel partial outputs across GPUs.

    Worker 0 computes y0 = x0 @ W0.
    Worker 1 computes y1 = x1 @ W1.

    All-reduce sums the partial outputs:
        y = y0 + y1

    Both workers receive the complete output y.
    """
    if ctx.TP_SIZE > 1:
        # if it fits launch it on our own P2P comm
        if ctx.TP_P2P is not None and ctx.TP_P2P.fits(x):
            return ctx.TP_P2P(x)
        dist.all_reduce(x)
    return x

class RMSNorm(nn.Module):
    """x / rms(x) * weight, computed in fp32"""
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float() # float32
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) \
                                 + self.eps) * self.weight.float()).to(x.dtype) # round to bf16
    
def rotary(x, cos, sin):
    x1, x2 = x.float().chunk(2, dim=-1)
    cos, sin = cos[:, None], sin[:, None]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)

def make_linear(cfg, in_features: int, out_features: int, bias: bool = False):
    if getattr(cfg, "quant", None) == "q8_0":
        return tq.QLinear(in_features, out_features, bias)
    return nn.Linear(in_features, out_features, bias=bias)

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_up_sizes = [cfg.intermediate_size, cfg.intermediate_size]
        self.gate_up_proj = make_linear(cfg, cfg.hidden_size, 2 * cfg.intermediate_size)
        self.down_proj = make_linear(cfg, cfg.intermediate_size, cfg.hidden_size)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        if ctx.TRITON_KERNELS:
            return tp_all_reduce(self.down_proj(tk.silu_and_mul(gate, up)))
        return tp_all_reduce(self.down_proj(F.silu(gate) * up))

def moe_reference(x, w13, w2, topk_weights, topk_ids):
    """
    Reference MoE: Loop over local experts, process the tokens
    routed to each expert, and accumulate their weighted outputs. 

    main issue is nonzero() that produces a data-dependent GPU-to-host
    sync, making it unusable for cuda graph capture, the fused triton
    implementation solves this
    """

    # x: [num_tokens, hidden_size]
    # w13: [num_experts, 2 * intermediate_size, hidden_size]
    # w2: [num_experts, hidden_size, intermediate_size]
    # topk_weights: [num_tokens, top_k]
    # topk_ids: [num_tokens, top_k]
    #
    # topk_ids[t, k] identifies the expert selected for token t at routing
    # topk_ids = torch.tensor([
    #     [0, 2],  # token 0 selects experts 0 and 2
    #     [1, 0],  # token 1 selects experts 1 and 0
    #     [2, 1],  # token 2 selects experts 2 and 1
    # ])

    # topk_weights = torch.tensor([
    #     [0.3, 0.7],  
    #     [0.1, 0.9],  
    #     [0.4, 0.6],  
    # ])

    # on e = expert 2:
    # tok = [0, 2]       # which tokens were assigned to expert 2?
    # slot = [1, 0]      # of the topk, which of the k was it?

    ### Create empty output to accumulate expert results into
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)

    ### get the intermediate size
    I = w2.shape[-1]

    ### For every expert
    for e in range(w13.shape[0]):

        ### find every token and top-k slot assignment routed to expert e. 
        ### tok cotains the token index (which token), slot is if the current expert
        ### is assigned to that token. If some token is not assigned to 
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)

        ### If empty, no tokens were assigned to this expert, skip
        if tok.numel() == 0:
            continue

        ### Otherwise index out only the tokens active for this expert
        ### and matmul with the w13[e].t() -> (T x H) @ (H x 2I)
        h = x[tok] @ w13[e].t()                      

        ### Swiglu on the two halves -> (T x I)
        h = F.silu(h[:, :I]) * h[:, I:]

        ### (h @ w2[e].t()).float() -> (T x I) @ (I x H) = (T x H)
        ### * topk_weights[tok, slot, None] -> index out the assigned weight for this expert and mul
        ### out.index_add_(0, tok...) -> in this token position add the weighted output in the final out
        out.index_add_(0, tok, (h @ w2[e].t()).float() * topk_weights[tok, slot, None])

    return out.to(x.dtype)

class SparseMoE(nn.Module):
    """
    Replaces the MLP in MoE layers. A small router scores every expert for every token, 
    the top_k experts run, and their outputs are summed weighted by their router probs

    The checkpoint stores each expert seperately like (expert.5.gate_proj.weight, ...)
    so we stack them into one and our kernel can index any expert by an offset

        w13: [E_local, 2 * I, H]   gate rows, then up rows
        w2:  [E_local, H, I]

    Under tensor parallel there are two ways to split the experts:

        TP-MoE: Every GPU holds all E experts, but each cut to I/tp of its
                width just like a dense MLP. This way we get perfect load 
                balance across GPUs
        
        Expert Parallel: GPU holds whole experts, so if we have 32 experts
                         and 2 gpus, each holds 16 experts. Each gpu has
                         its copy of the full input hidden state, so each 
                         runs its own experts on the tokens routed to them
                         and writes zero for the rest. (i.e. if token 8
                         is assigned to expert 7 and 14, and GPU0 holds experts
                         0-15 and GPU1 holds 16-31, then GPU0 will do the weighted
                         sum of the expert outputs and GPU1 will just set 0 for that token. 
                         On the other hand if the experts are 7 and 20, then
                         GPU0 will run expert 7 and multiply by weight, GPU1 will
                         will run expert 20 and multiply by weight, at the end we
                         sum the contributions from different GPUs and that does
                         the full accumulation!)

    """
    def __init__(self, cfg):
        super().__init__()

        ### Grab configuration shape
        self.E = cfg.num_experts
        self.H = cfg.hidden_size
        self.I = cfg.moe_intermediate_size
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = getattr(cfg, "norm_topk_prob", True) # apply softmax to topk router logits

        ### the router is tiny, every GPU keeps a full copy and routes every token ###
        self.gate = nn.Linear(self.H, self.E, bias=False)

        # get which experts this rank is responsible for
        self.first_expert, self.num_local = getattr(cfg, "local_experts", (0, self.E))
        self.expert_parallel = self.num_local < self.E

        self.quant = getattr(cfg, "quant", None)
        if self.quant:
            self.w13_stack = tq.ExpertStack(self.num_local, 2 * self.I, self.H)
            self.w2_stack = tq.ExpertStack(self.num_local, self.H, self.I)
        else:
            self.w13 = nn.Parameter(torch.empty(self.num_local, 2 * self.I, self.H))
            self.w2 = nn.Parameter(torch.empty(self.num_local, self.H, self.I))

        ### global expert id -> local id on this GPU, or -1 if another GPU owns it ###
        expert_map = torch.full((self.E,), -1, dtype=torch.long)
        expert_map[self.first_expert:self.first_expert + self.num_local] = torch.arange(self.num_local)
        self.register_buffer("expert_map", expert_map, persistent=False)

    def expert_weights(self):
        if self.quant:
            return self.w13_stack.w, self.w2_stack.w
        else:
            return self.w13, self.w2

    def _place(self, e, proj, w):
        """
        place expert e's gate/up/down into the stacked weights
        """
        I = self.I
        if self.quant:
            # proj is "gate_proj", "up_proj", "down_proj"
            # gate and up share a matrix, so gate starts at 0, but up starts at I (halfway point)
            stack, start = {"gate_proj": (self.w13_stack, 0), "up_proj": (self.w13_stack, I),
                            "down_proj": (self.w2_stack, 0)}[proj]
            stack.put(e, start, w)

        else:
            dst = {"gate_proj": self.w13[e, :I], "up_proj": self.w13[e, I:], "down_proj": self.w2[e]}[proj]
            dst.copy_(w)

    def load_expert(self, expert: int, proj: str, fh, key: str, rank: int, tp: int) -> bool:
        """copy one checkpoint tensor (experts.{expert}.{proj}.weight) into the stacked weights"""
        e = expert - self.first_expert
        if not 0 <= e < self.num_local:
            return False                          # another GPU's expert, don't even read it

        ### EP keeps whole experts. TP-MoE slices gate/up by rows and down by columns ###
        ### exactly like the dense MLP, which load_shard does by name (quantized weights too) ###
        w = fh.get_tensor(key) if self.expert_parallel else load_shard(fh, key, rank, tp)
        self._place(e, proj, w)
        return True

    def load_expert_weight(self, expert, proj, w, rank, tp):
        """
        load expert for a GGUF's expert, which comes stacked and already decoded. W is one expert
        of shape [N x K] in the file's format
        """
        e = expert - self.first_expert
        if not 0 <= e < self.num_local:
            return False
        if tp > 1 and not self.expert_parallel:
            if proj == "down_proj":
                n = w.shape[1] // tp
                w = w[:, rank * n:(rank + 1) * n]
            else:
                n = w.shape[0] // tp
                w = w[rank * n:(rank + 1) * n]
        self._place(e, proj, w)
        return True
    
    def forward(self, x):
        if ctx.TRITON_KERNELS:
            ### the routing below in one kernel, then the fused expert GEMMs ###
            topk_weights, topk_ids = tk.moe_route(self.gate(x), self.top_k, self.norm_topk_prob,
                                                  self.expert_map)

            w13, w2 = self.expert_weights()
            fused_moe = tq.fused_moe if self.quant else tk.fused_moe

            # tensor parallel with our all-reduce: it sums each token's top_k expert rows too
            # one kernel instead of fused_moe's sum and then the all-reduce
            if ctx.TP_P2P is not None and ctx.TP_P2P.fits(x, 1):
                rows = fused_moe(x, w13, w2, topk_weights, topk_ids, sum_topk=False, num_experts=self.E)
                return ctx.TP_P2P(rows, topk=self.top_k)
            return tp_all_reduce(fused_moe(x, w13, w2, topk_weights, topk_ids, num_experts=self.E))
        
        ### route: softmax over all experts, keep the top_k, optionally renormalize them ###
        probs = self.gate(x).float().softmax(-1)
        topk_weights, topk_ids = probs.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)

        ### global ids -> local ids (-1 for other GPUs' experts under EP) ###
        topk_ids = self.expert_map[topk_ids]

        ### all reduce between GPUs
        return tp_all_reduce(moe_reference(x, self.w13, self.w2, topk_weights, topk_ids))

def add_rmsnorm(norm: RMSNorm, x, residual):
    """
    residual += x, then norm(residual): one kernel with the Triton kernels on.
    Returns (normed, residual). residual=None (the first layer): nothing to add yet
    """
    if ctx.TRITON_KERNELS:
        if residual is None:
            return tk.rmsnorm(x, norm.weight, norm.eps), x
        return tk.rmsnorm(x, norm.weight, norm.eps, residual=residual), residual
    residual = x if residual is None else residual + x
    return norm(residual), residual

def llama3_rope_scaling(inv_freq, rope):
    """
    llama 3.1 stretches rope to long contexts by frequency band
    https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py
    """
    factor, low, high = rope["factor"], rope["low_freq_factor"], rope["high_freq_factor"]
    old_context = rope["original_max_position_embeddings"]
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > old_context / low, inv_freq / factor, inv_freq)

    smooth = (old_context / wavelen - low) / (high - low)
    blended = (1 - smooth) * scaled / factor + smooth * scaled
    in_between = (wavelen >= old_context / high) & (wavelen <= old_context / low)
    return torch.where(in_between, blended, scaled)

def yarn_rope_scaling(inv_freq: torch.Tensor, rope: dict, theta: float):
    """
    YaRN (arxiv.org/abs/2309.00071): stretch a model trained on original_max_position_embeddings
    https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py
    """
    D = 2 * inv_freq.numel()
    factor, old_context = rope["factor"], rope["original_max_position_embeddings"]

    ### attention factor: given, or 0.1 * ln(factor) + 1 (DeepSeek's mscale variant: a ratio of two)
    mscale = lambda s, m=1.0: 1.0 if s <= 1 else 0.1 * m * math.log(s) + 1.0
    attention_factor = rope.get("attention_factor")
    if attention_factor is None:
        m, m_all = rope.get("mscale"), rope.get("mscale_all_dim")
        attention_factor = mscale(factor, m) / mscale(factor, m_all) if m and m_all else mscale(factor)

    ### which dimension pairs make beta_fast / beta_slow turns over the original context
    turns_to_dim = lambda turns: D * math.log(old_context / (turns * 2 * math.pi)) / (2 * math.log(theta))
    low, high = turns_to_dim(rope.get("beta_fast") or 32), turns_to_dim(rope.get("beta_slow") or 1)
    if rope.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, D - 1)

    ### ramp 0 -> 1 from dimension pair low to high: 0 keeps the frequency, 1 interpolates it
    ramp = ((torch.arange(D // 2, dtype=torch.float64) - low) / (high - low if high != low else 0.001)).clamp(0, 1)
    return inv_freq / factor * ramp + inv_freq * (1 - ramp), attention_factor

def rope_tables(cfg, max_position: int, layer_type: str | None = None):
    """
    RoPE's cos and sin for every absolute position with the options of plain rope. Some models like Olmo3 have different
    rope parameters based on the layer (sliding uses plain, full attention uses yarn) so we need to update accordingly. 
    """
    rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    if layer_type is not None and layer_type in rope:
        rope = rope[layer_type]
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    assert rope_type in ("default", "llama3", "yarn"), \
        f"RoPE type {rope_type!r} isn't supported (default, llama3, yarn)"

    theta = rope.get("rope_theta") or getattr(cfg, "rope_theta", None) or 10000.0
    D = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads

    inv_freq = 1.0 / theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D)
    scale = 1.0    
    if rope_type == "llama3":
        inv_freq = llama3_rope_scaling(inv_freq, rope)
    elif rope_type == "yarn":
        inv_freq, scale = yarn_rope_scaling(inv_freq, rope, theta)
    freqs = torch.outer(torch.arange(max_position, dtype=torch.float64), inv_freq)
    return (freqs.cos() * scale).float(), (freqs.sin() * scale).float()
    
def shard_config(cfg, tp: int, rank: int, expert_parallel: bool = False):
    """
    The per-GPU model is the same architecture with 1/tp of the attention
    heads, KV heads and MLP width, so the model code needs no changes at all.
    MoE models also get 1/tp of every expert's width (TP-MoE), or with
    expert_parallel, all the width of 1/tp of the experts (see SparseMoE)
    """
    H, Hkv, I = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size
    assert H % tp == 0 and Hkv % tp == 0 and I % tp == 0, \
        f"heads {H}, kv heads {Hkv}, intermediate {I} must all divide by tensor parallel size {tp}"

    ### Create a copy of the config ###
    cfg = copy.deepcopy(cfg)

    ### Update the config ###
    cfg.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // H  # keep the full model's head size
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size = H // tp, Hkv // tp, I // tp

    ### MoE: either slice every expert (like the dense MLP) or hand out whole experts ###
    E = getattr(cfg, "num_experts", 0) or 0
    if E and expert_parallel:
        assert E % tp == 0, f"{E} experts must divide by tensor parallel size {tp}"
        cfg.local_experts = (rank * E // tp, E // tp)   # (first global expert id, how many)
    elif E:
        assert cfg.moe_intermediate_size % tp == 0, \
            f"moe_intermediate_size {cfg.moe_intermediate_size} must divide by tensor parallel size {tp}"
        cfg.moe_intermediate_size //= tp

    return cfg

def vocab_parallel_embed(embed_tokens: nn.Embedding, input_ids: torch.Tensor):
    """
    With Tensor Parallel no GPU has the whole table, so each one looks up
    the tokens in its own slice and leaves zero everywhere else. The all-reduce
    then adds them up to get the full embedding everywhere. This mainly saves
    some per-gpu memory as each doesn't need to store the full table
    """
    if ctx.TP_SIZE == 1:
        return embed_tokens(input_ids)

    # the token ids this gpu holds are from lo to lo + n
    n = embed_tokens.num_embeddings
    lo = ctx.TP_RANK * n
    mine = (input_ids >= lo) & (input_ids < lo + n)

    # offset to start at 0 (clamp just keeps the other gpus indexes in bound)
    # but of course they will be garbage data so we multiply by the mask,
    # zeroing out all the positions this GPU is not responsible for
    x = embed_tokens((input_ids - lo).clamp(0, n-1)) * mine.unsqueeze(-1)

    return tp_all_reduce(x)

def vocab_parallel_logits(hidden: torch.Tensor, 
                          embed_tokens: nn.Embedding, 
                          lm_head: nn.Module | None,
                          vocab_size: int):
    """
    the lm_head is split across gpus, so each gpu performs its contribution and then we allgather the output
    """
    if ctx.TP_SIZE == 1:
        return hidden @ embed_tokens.weight.t() if lm_head is None else lm_head(hidden)

    ### If distributed, each rank predicts its own chunk of the vocab (for each token)
    ### and if we have 2 gpus, each GPU predcts half the vocab that needs to be gathered
    V = vocab_size
    n = -(-V//ctx.TP_SIZE) # ceiling div

    ### If weights are tied, this is easy, this GPU already only contains this slice of
    ### the vocabularize size, so just multiply and move on!
    if lm_head is None:
        part = hidden @ embed_tokens.weight.t()

    ### If the LM Head doesnt share weights then those weights have been split, and
    ### if our goal is the final [T x V], each gpu has a portion of those V (zeroed out)
    ### for invalid locations
    else:
        part = lm_head(hidden)

    ### Each rank now has [T x ceil(V/TP_SIZE)] outputs, we need to concat on the last dimension
    ### So rank 0 (responsible for sampling) has the full vocab size
    parts = part.new_empty(ctx.TP_SIZE, *part.shape)
    dist.all_gather_into_tensor(parts, part.contiguous())

    ### [GPU, row, slice] -> [row, GPU * slice] = [row, vocab].
    return parts.permute(1,0,2).reshape(part.shape[0], ctx.TP_SIZE * n)[:, :V] # clipped to actual vocabulary

def layer_window(cfg, i: int):
    """
    Layer i's sliding window (a query at p sees keys (p - window, p]), None for full attention.

    Configs with layer_types say it per layer: "sliding_attention" layers use sliding_window.
    (Qwen2 / Qwen3 carry a sliding_window too, but only use it with use_sliding_window, which
    their config already folds into layer_types, so by default they're all "full_attention".)
    Mistral's config has no layer_types: its sliding_window, when set, is on every layer
    """
    window = getattr(cfg, "sliding_window", None)
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is not None:
        return window if layer_types[i] == "sliding_attention" else None
    return window

def norm_rope_write_kv(q, 
                       k, 
                       v, 
                       cos, 
                       sin, 
                       kv_cache, 
                       q_norm: RMSNorm | None = None, 
                       k_norm: RMSNorm | None = None,
                       kv_group: int = 0):
    """
    Everything between the q/k/v projection and the paged attention. kv_group: the layer's KV
    layer group, whose page table (in ctx.ATTN_META) says where this step's K/V goes
    """
    if ctx.TRITON_KERNELS:
        meta = ctx.ATTN_META[kv_group] if ctx.ATTN_META is not None else None
        cache_args = {}
        if meta is not None:
            cache_args = {"v": v, "k_cache": kv_cache[0], "v_cache": kv_cache[1], "slot_mapping": meta.slot_mapping}
        tk.qk_norm_rope(q, k, cos, sin,
                        q_norm.weight if q_norm is not None else None,
                        k_norm.weight if k_norm is not None else None,
                        q_norm.eps if q_norm is not None else 0.0,
                        **cache_args)
        return q, k

    if q_norm is not None:
        q, k = q_norm(q), k_norm(k)

    return rotary(q, cos, sin), rotary(k, cos, sin)

def paged_attend(q, k, v, kv_cache, window: int | None = None, kv_group: int = 0):
    """
    The paged part of attention, for any model's attention layer:

        1) write this step's new K/V into the page pool (unless norm_rope_write_kv's fused
           Triton kernel already did)
        2) attend over each request's context with the engine's attention backend (ctx.ATTN_FN),
           within a sliding window if the layer has one

    kv_group: the layer's KV layer group, whose page table (in ctx.ATTN_META) addresses its pages
    """
    if ctx.ATTN_META is None:  # profiling run: shapes only
        return q * 0
    meta = ctx.ATTN_META[kv_group] # this step's metadata for this layer's group, set by the engine

    # Write this step's new K/V into the page pool before attention
    # (slot_mapping has one slot per token, padding tokens go to the null page 0)
    k_cache, v_cache = kv_cache[0], kv_cache[1]
    Hkv, D = k.shape[1], k.shape[2]

    if not ctx.TRITON_KERNELS:
        k_cache.view(-1, Hkv, D).index_copy_(0, meta.slot_mapping, k)
        v_cache.view(-1, Hkv, D).index_copy_(0, meta.slot_mapping, v)

    return ctx.ATTN_FN(q, k_cache, v_cache, meta, D ** -0.5, window)
