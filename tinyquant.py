"""
tinyquant: quantized weights for tinyserve in 3 ways:

    python serve.py serve --model Qwen/Qwen3-8B --quantize q8_0               a bf16 checkpoint, quantized as it loads
    python serve.py serve --model Qwen/Qwen3-8B --gguf Qwen3-8B-Q4_K_M.gguf   llama.cpp's files
    python serve.py serve --model Qwen/Qwen3-30B-A3B-GPTQ-Int4                pre-quantized HF (FP8 / AWQ / GPTQ)

Quantization is a popular technique to run large models with smaller memory footprints, and the performance
degradation is typically tied to the level of quantization applied. As we have seen before, LLM decoding is
limited by memory bandwidth, how fast can move the weights from DRAM to cache to perform our matmul ops. This 
means if we can reduce the memory usage by quantization we get both a reduced memory footprint allowing us to 
fit larger models as well as faster transfers!

The general idea:

    for each parameter we keep a small integer  as well as a scale, the typical formulation is 
    w ~= scale * q

    Example: three weights [0.254, -0.1, 0.02] in int8. q has to fit in -127..127, so pick the
    scale that maps the biggest weight to 127

        scale = 0.254 / 127 = 0.002     q = round(w / scale) = [127, -50, 10]

    and scale * q gives back 0.254, -0.1, 0.02. The rounding is where we lose a little precision.

    Now if an entire tensor shared a single scale, one big weight (an outlier weight) would stretch
    it and small weights would round to basically 0... so isntead of having a single scale for the full
    matrix, we break it up into chunks of 32 weights, and each chunk has its own scale. 

    How do we perform operations then? we cant really matmul with these quantized values. And that is totally
    correct! The way we do this is our triton kernels load chunks of weights and their cooresponding scales, 
    and only in register do we rapdily dequantize back to bfloat16 before doing our operation!

There are a bunch of formats that you can pick from, but for simplicity we just support the most common ones used
if you want more advanced quantization, go use llama.cpp or something else!!


        8-bit   Q8Weight    int8 q + fp16 scale per group (+ optional fp16 offset per group)
        4-bit   Q4KWeight   4-bit q two per byte + fp16 scale and offset per group

        source                       how a weight is stored                bits in file   ours   layout
        --quantize q8_0 (bf16)       scale * q, per 32                     16             8.5    8-bit
        GGUF Q8_0                    scale * q, per 32                     8.5            8.5    8-bit
        GGUF Q6_K                    scale * (q - 32), per 16              6.56           9      8-bit
        GGUF Q5_K                    scale * q + offset, per 32            5.5            9      8-bit
        GGUF Q4_K                    scale * q + offset, per 32            4.5            5      4-bit
        GGUF F32 / F16 / BF16        plain floats (norms, ...)             32 / 16        16     bf16
        HF fp8                       e4m3 * scale, 128 x 128 block         8.125          8.125  8-bit (bytes stay e4m3)
        HF awq / gptq                scale * (q - zero), 4-bit, per 128    4.25           4.25   4-bit

Mixed Formats

    A GGUF file may be named Q4_K_M, meaning its a medium sized 4bit quantization. But that doesnt necessarily
    mean ALL the weights inside are 4 bit. For example:

        file       mostly    the rest
        Q8_0       Q8_0      F32 norms
        Q6_K       Q6_K      F32 norms
        Q5_K_M     Q5_K      Q6_K output layer and some attn_v / ffn_down
        Q4_K_M     Q4_K      Q6_K output layer and some attn_v / ffn_down
        Q3_K_*, Q2_K         hold Q3_K / Q2_K tensors: not supported 

    This means that one model can have both 8bit and 4bit side by side

How a linear layer runs (linear_q8, linear_q4k)

    M is the number of tokens being processed this step:

        M == 1 uses a special GEMV kernel, specifically for Matrix Vector multiplication to give fastest single decode
        1 < M < 1024 uses a tensor-core kernel, but is limited by how fast triton grouped matmuls can go
        M > 1024 long prefills work best if we just dequantize and use the faster CUBLAS, as it beats any kernel I can write

MoE support

    We wrote a fused_moe in tinykernels earlier, we now just add onto it support for dequantization

    
"""
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
import tinykernels as tk

Q8_GROUP = 32           # Q8_0: every 32 weights along a row share one fp16 scale
ROWS_AT_ONCE = 4096     # rows unpacked/dequantized per pass: bounds the int32/fp32 temporaries
DEQUANT_MIN_M = 1024    # min tokens after which we just do normal CUBLAS matmuls
DEQUANT_SLICE = 1 << 27 # weights dequantized at once (2**27 elements, 256 MB in bf16)
GEMV_MAX_M = 1          # only if we have 1 token will we do GEMV, otherwise we move onto our other methods
FP8_BLOCK = 128         # an FP8 checkpoint's weights share one scale per 128 x 128 block

# GGUF -> HF naming
GGUF_LAYER_NAMES = {
    "attn_norm": "input_layernorm", 
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj", 
    "attn_k": "self_attn.k_proj", 
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", 
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm", 
    "ffn_gate_inp": "mlp.gate",
    "ffn_gate": "mlp.gate_proj", 
    "ffn_up": "mlp.up_proj", 
    "ffn_down": "mlp.down_proj"
}
GGUF_EXPERT_NAMES = {
    "ffn_gate_exps": "gate_proj", 
    "ffn_up_exps": "up_proj", 
    "ffn_down_exps": "down_proj"
}
GGUF_OTHER_NAMES = {
    "token_embd.weight": "model.embed_tokens.weight", 
    "output.weight": "lm_head.weight",
    "output_norm.weight": "model.norm.weight"
}

# what each format stores per quantized layer X (X.<part>), for the loader to collect
HF_QUANT_PARTS = {"fp8": ("weight", "weight_scale_inv"),
                  "awq": ("qweight", "qzeros", "scales"),
                  "gptq": ("qweight", "qzeros", "scales", "g_idx")}

# AWQ's nibble order. GPTQ is in normal order (0, 1, 2, 3, ... 7), but AWQ packs in the
# order of (0, 2, 4, 6, 1, 3, 5, 7), so to undo it we do (0, 4, 1, 5, 2, 6, 3, 7)
# https://docs.vllm.ai/en/v0.32.0/api/vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear/
AWQ_NIBBLE = (0, 4, 1, 5, 2, 6, 3, 7)

def _rowwise(fn, *tensors, **kwargs):
    """
    fn(*tensors) a chunk of rows at a time. The unpackers, dequantizers cast to fp32/int32 temporarily
    to avoid extra precision loss. This means if we tried to do a large tensor at once we would OOM. 
    thus we perform these ops on a chunk of the tensor at a time
    """
    # flatten to rows, all the tensors share their leading dims
    lead = tensors[0].shape[:-1]
    flat = [t.reshape(-1, t.shape[-1]) if t is not None else None for t in tensors]
    chunk = lambda i: fn(*(t[i:i + ROWS_AT_ONCE] if t is not None else None for t in flat), **kwargs)
    n = flat[0].shape[0]

    # run the first chunk which tells us how many outputs fn has and their dtypes
    first = chunk(0)
    single = not isinstance(first, tuple)
    first = (first,) if single else first

    # small enough to do in one go
    if n <= ROWS_AT_ONCE:
        outs = first
    else:
        # Run the rest on a preallocation
        outs = [torch.empty((n, *f.shape[1:]), dtype=f.dtype, device=f.device) for f in first]

        # write the first one we grabbed already
        for o, f in zip(outs, first):
            o[:ROWS_AT_ONCE] = f

        # write the rest
        for i in range(ROWS_AT_ONCE, n, ROWS_AT_ONCE):
            for o, p in zip(outs, (chunk(i),) if single else chunk(i)):
                o[i:i + ROWS_AT_ONCE] = p

    # put the leading dims back
    outs = [o.reshape(*lead, o.shape[-1]) for o in outs]
    return outs[0] if single else tuple(outs)

def _quantize_q8_0_rows(w):
    """
    Quantize weights using llama.cpp Q8_0 format. 

    We split the last dimension into groups of 32 (we can set this but this is our default). 
    Each group shares one FP16 scale, computed as max(abs(w)) / 127

    Quantization uses FP32 intermediates to avoid any unecessary precision loss. How this works
    is pretty simple:

        w = [..., K]

        Each group of 32 along K gets its own scaling weight

        d = max(abs([..., K//32, 32]), axis=-1) / 127

        Incase a group was all zero, then when we divide by d, we get an error, 
        all zero group are just zero even after quantization so we just set them that way

        x = [..., K//32, 32] * [..., K//32, 1] = w_reshaped * d

        Now that x has been scaled so all the values are between -127 and 127, we just
        round each to the nearest integer!
    """
    
    # What is the last dimension of our tensor
    K = w.shape[-1]
    assert K % Q8_GROUP == 0, f"last dim {K} isn't a multiple of {Q8_GROUP}"

    # split K into chunks of Q8_GROUP and compute the scale that would map
    # each group's biggest (absolute) weight to 127 (largest int8)
    groups = w.float().reshape(*w.shape[:-1], K // Q8_GROUP, Q8_GROUP)
    d = groups.abs().amax(-1) / 127

    # an all zero group has d = 0, so to avoid dividing by that we set it to zero
    # and then multiply all weights by its respective group scale, this makes our
    # results approximately between -127 -> 127.
    x = groups * torch.where(d > 0, 1/d, 0)[..., None]

    # Now we have to round to integers. All rounding is to the nearest integer, except
    # for perfectly halfway cases, then we round away from zero
    # 1.2 -> 1, 1.5 -> 2, 1.8 -> 2, -1.2 -> -1, -1.5 -> -2, -1.8 -> -2
    q = torch.sign(x) * torch.floor(x.abs() + 0.5)

    return q.to(torch.int8).reshape(w.shape), d.half()

def quantize_q8_0(w):
    """
    Quantize q8_0 on chunks of rows at a time
    """
    return _rowwise(_quantize_q8_0_rows, w)

def _dequantize_q8_0_rows(q, scale, offset, dtype):
    """
    Undo the quantization steps in quantize_q8_0 and return back in the dtype we want
    """
    group = q.shape[-1] // scale.shape[-1]

    # we need to repeat scale to match q. For example q could be (2x64), with a group size
    # of 32, our scale is (2 x 2), so we simply need to repeat each row so we get:
    # each group's scale onto every weight in it: [s0, s1] -> [s0, s0, ..., s1, s1, ...]
    w = q.float() * scale.float().repeat_interleave(group, -1)

    ### some quantization methods have both a scale and an offset, so we add that here
    if offset is not None:
        w = w + offset.float().repeat_interleave(group, -1)

    return w.to(dtype)

def dequantize_q8_0(q, scale, dtype=torch.bfloat16, offset=None):
    """
    dequantization with optional offset
    """
    return _rowwise(_dequantize_q8_0_rows, q, scale, offset, dtype=dtype)

### A Simple GEMV just to warmup
@triton.jit
def _gemv_q8_simple_kernel(
    x_ptr, 
    q_ptr, 
    s_ptr, 
    y_ptr, 
    N,
    K, 
    G: tl.constexpr, 
    BLOCK_N: tl.constexpr, 
    BLOCK_K: tl.constexpr
):
    """
    Generalized Matrix Vector Multiplication: y = W @ x -> (N x K) (K)

    W is also stored in the Q8_0 style quantized format:
        - q [N, K]: int8 quantized weights, stored row-major.
        - s [N, K // G]: one scale per group of G consecutive weights.
        - x [K]: input vector.
        - y [N]: output vector.
    
    Each program works on BLOCK_N output rows, it iterates over K in BLOCK_K
    sized chunks, and dequantized the weights, multiplies by x, and accumulates
    the dot product in fp32.

    This is an unfused reference as we load a scale for every weight rather than
    dequantizing and reducing each quantization group seperately. 

    This operation is memory bound, each quantized weight is read once and contributes
    exactly one multiply-add. Int8 weights require half the bandwidth of bf16. We use
    ordinary vectorized loads and fp32 accumulation rather than tensor cores, which 
    are poorly utilized for GEMV due to the lack of a substantial M dimension (we would
    have to pad to 16)
    """

    # which chunk of N are we loading?
    pid = tl.program_id(0)

    # assign BLOCK_N consecutive output rows to this program
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N) # [BLOCK_N]
    n_ok = offs_n < N

    # Each row has its independent dot product
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # Walk over the input dim in BLOCK-K sized chunks
    # the wrapper guarantees K is divisble by BLOCK_K
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K) # [BLOCK_K]

        # load a [BLOCK_N, BLOCK_K] tile from quantized weights
        q = tl.load(
            q_ptr + offs_n[:, None] * K + offs_k[None, :],
            mask=n_ok[:, None],
            other=0
        ).to(tl.float32) # cast this block to higher precision

        # Lookup the scale corresponding to teach weight. Every G
        # consecutive weights in a row share one scale. This simpler
        # implementation will repeat the load for repeat scale loads
        # within a group for now, later caching will make this better

        # offs_n[:, None] * (K//G) -> move to the correct chunk of N
        # offs_k // G -> for the chunk of K we are processing, what group
        # does it fall in?
        s = tl.load(
            s_ptr + offs_n[:, None] * (K // G) + (offs_k // G)[None, :],
            mask=n_ok[:, None],
            other=0.0
        ).to(tl.float32)

        # Load the corresponding chunk of k from the vector
        x = tl.load(x_ptr + offs_k).to(tl.float32)

        # Dequantize, Multiply, Accumulate
        # [BLOCK_N x BLOCK_K] * [BLOCK_N x BLOCK_K] * [1 x BLOCK_K]
        # = [BLOCK_N x BLOCK_K] -> sum(axis=1) to accum contributions from K
        acc += tl.sum(q * s * x[None, :], axis=1)

    # write the accumulated data for that chunk of N
    tl.store(y_ptr + offs_n, acc.to(y_ptr.dtype.element_ty), mask=n_ok)

### GEMV (technically GEMM) for small M (no tensor cores) ###
def _prune_gemv_configs(configs, named_args, **kwargs):
    """
    We will prefilter configs from the autotuner that breaks any of the following conditions;

        1. K steps divide K exactly (the inner dimension, then there is no padding)
        2. We wont need this yet, but later when we go down to 4bit, we know each
           byte can hold upto 8bit of information, so we will pack 2 4bit values
           into a single 8bit value. We just have to ensure that our BLOCK_K
           is always divisible by 2. This doesnt really apply to our 8bit right
           now but will later!
        3. Each block upcasts to float32, make sure our BLOCK_N x BLOCK_K isnt too big
           I pick 16384, but i need to tune this a
        4. We want to make sure each chunk of K we process contains full groups. For example
           if our BLOCK_K = 128 and our QGROUP is 32 we are processing 4 full groups at a time,
           but on the other hand, if BLOCK_K was 100 for some reason, we would only have partial
           groups and indexing is more annoying
    """

    K = named_args["K"]

    # only the 4bit gemv later has one, for 8bit this is missing and is set to 1
    H = kwargs.get("H", named_args.get("H", 1))

    QGROUP = kwargs.get("QGROUP", named_args.get("QGROUP", 1)) # the 8-bit GEMV's group size; the 4-bit one has none

    return [c for c in configs if K % c.kwargs["BLOCK_K"] == 0 and c.kwargs["BLOCK_K"] % (2 * H) == 0
            and c.kwargs["BLOCK_K"] % QGROUP == 0
            and c.kwargs["BLOCK_N"] * c.kwargs["BLOCK_K"] <= 16384] or configs[:1]

@triton.autotune(configs=[triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w)
                          for bn in (8, 16, 32, 64) for bk in (256, 512, 1024) for w in (2, 4, 8)],
                 key=["N", "K", "QGROUP", "HAS_OFFSET", "FP8"],
                 prune_configs_by={"early_config_prune": _prune_gemv_configs},
                 do_bench=lambda fn, quantiles: triton.testing.do_bench(fn, warmup=5, rep=20, quantiles=quantiles))
@triton.jit()
def _gemv_q8_kernel(
    x_ptr, 
    q_ptr, 
    s_ptr, 
    o_ptr, 
    y_ptr,  # Input, quantized weights, scales, optional offsets, output
    N, 
    K,
    stride_qn, 
    stride_sn, 
    HAS_OFFSET: tl.constexpr,            # Whether quantization uses per-group offsets
    QGROUP: tl.constexpr,                # Number of weights sharing one scale
    FP8: tl.constexpr,                   # Whether weights are stored as FP8 bytes
    BLOCK_N: tl.constexpr,               # Output columns handled by one program
    BLOCK_K: tl.constexpr,               # Input/weight elements processed per K iteration
):
    """
    compute y = dequant(q) @ x for 1 token without tensor cores. 

    Our weights can also be either INT8 or FP8. GPUs before hopper cant actually
    do an operations with FP8 as there is no support, but we can store data in
    that format and dequantize on the fly as we are doing here (atleast ampere can)

    Both INT8 and FP8 store on byte per weight plus a shared scale, but they
    differ in the 256 values they can represent. 

        int8: Whole numbers from -127 to 127 spaced evenly.
        fp8 (E4M3): Small floating point numbers with S EEEE MMM (1 sign bit, 4 exponential bits (bias 7)) and 3 mantissa
    
    This is why FP8 handles a wide spread of magnitudes better and we need one scale value for larger blocks. INT8
    can also be more precise as we saw, but requires smaller groups focing us to store more float16 scale values
    """

    # which block of N are we processing? Mask any extra
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]
    n_ok = offs_n < N

    # Indices within a current K tile
    offs_k = tl.arange(0, BLOCK_K)

    # Number of quantization groups in the current K tile (we make sure block_k is
    # divisible by QGroups, so only full groups need to be handled)
    G: tl.constexpr = BLOCK_K // QGROUP
    offs_gr = tl.arange(0, G)

    # where each of our weight rows (and its scales) starts
    q_rows = q_ptr + offs_n[:, None].to(tl.int64) * stride_qn    # [BLOCK_N, 1] pointers
    sn = offs_n[:, None].to(tl.int64) * stride_sn                # [BLOCK_N, 1] offsets

    # one fp32 accum for both token and output
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):

        # Get this steps weights [BLOCK_N x BLOCK_K]
        w = tl.load(q_rows + (k + offs_k)[None, :], mask=n_ok[:, None], other=0)

        if FP8:
            # If we have FP8, ampere systems lack the ability to just cast to float16, a newer
            # GPU could just do this without issues. But luckily the translation can be 
            # done at the bit level really easily!

            # w in this case IS FP8, but we view it as uint8 as they take the same bits, just
            # organized differently. Nothing is converted, the bits are the same, but 
            # we will just move around the raw bytes to get what we want 

            # There are two format:
            #     e4m3:  S EEEE  MMM          1 sign, 4 exponent (bias 7),   3 mantissa
            #     fp16:  S EEEEE MMMMMMMMMM   1 sign, 5 exponent (bias 15)
            #
            # notice that e4m3 (our fp8) can fit inside fp16, so lets convert it, and then
            # we can simply cast from float16 to float32 Lets use [0 1001 100] as an example

            # first we have to widen to 16 bits, unsined so the top 8 bits (15...8) are zero
            # so we have [0000 0000 0 1001 100] now
            b = w.to(tl.uint16)

            # b & 0x7F is mask like [0000 0000 0 1001 100] & [0000 0000 0111 1111] = [0000 0000 0 1001 100]
            # which means we are keeping the exponent + mantissa bits but dropping the sign for now
            # (b & 0x7F) << 7 means move those 7 bits up by 7 positions so they land where
            # FP16 expects the exponent and mantissa:
            #     before:  0000 0000 0 1001 100
            #     after:   0010 0110 0000 0000  
            #  
            #              S EEEEE MMMMMMMMMM
            #              0 01001 1000000000  
            # EEEE fills the low 4 bits of FP16's 5-bit exponent field (bit 14 stays 0),
            # so the exponent field value is still 9. MMM becomes the top 3 bits of the
            # 10-bit mantissa with the bottom 7 bits zeroed (still a significand of 0.5)
            # b & 0x80 (0000 0000 1000 0000) keeps only the sign bit, then << 8 moves it
            # from bit 7 to bit 15, which is exactly where FP16 stores its sign:
            #     0000 0000 1000 0000 << 8 = 1000 0000 0000 0000
            # The | stitches the two pieces together.
            # The final bit pattern is interpreted as fp16 (bias 15)
            #     2^(9 - 15) * (1 + 0.5) = 2^(-6) * 1.5 = 0.0234375
            # The original fp8 (bias 7) was
            #     2^(9-7) * (1 + 0.5) = 6.0
            # notice that 6 / 256 = 0.0234375, so this conversion is off by a factor of 256
            # which we can fold into our scaling ahead of time! (always off by a 2^-8 factor)
            w = (((b & 0x7F) << 7) | ((b & 0x80) << 8)).to(tl.float16, bitcast=True)

        # we can now always cast to fp32
        w = w.to(tl.float32)

        # the G scales that cover this step: group k // QGROUP [BLOCK_N x G]
        s = tl.load(s_ptr + sn + (k // QGROUP + offs_gr)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)

        if HAS_OFFSET:
            # Q5_K w = scale * q + offset, one offset per group too
            o = tl.load(o_ptr + sn + (k // QGROUP + offs_gr)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)

        # sum_k(wx) = sum_k[(s * q + o)x] = s*sum_k(qx) + o*sum_k(x)
        # token m's activations for this k step [BLOCK_K]
        x = tl.load(x_ptr + k + offs_k).to(tl.float32)

        # [BLOCK_N x BLOCK_K] * [1 x BLOCK_K] = [BLOCK_N x BLOCK_K]
        # Now BLOCK_K can contain many groups, we need to multiply each group by its scale (and add the optional
        # offset if needed) and then sum across the BLOCK_K dim 
        # reshape [BLOCK_N x BLOCK_K] -> [BLOCK_N x G x Q_GROUP]
        # sum first across Q_GROUP -> [BLOCK_N x G] 
        # multiply by scale [BLOCK_N x G] * [BLOCK_N x G] -> [BLOCK_N x G]
        # accumulate across the groups again
        # [BLOCK_N x G] -> [BLOCK_N]
        per_group = tl.sum(tl.reshape(w * x[None, :], (BLOCK_N, G, QGROUP)), 2) # [BLOCK_N, G]
        out = tl.sum(per_group * s, 1) # [BLOCK_N]

        if HAS_OFFSET:
            out += tl.sum(o * tl.sum(tl.reshape(x, (G, QGROUP)), 1)[None, :], 1)

        # accumulate 
        acc += out
        
    # Write [BLOCK_N]
    tl.store(y_ptr + offs_n, acc.to(y_ptr.dtype.element_ty), mask=n_ok)

### GEMM that uses Tensor Cores ###
def _linear_m_class(M: int) -> int:
    """token-count class a dense quantized matmul is tuned for: 16, 32, 64, 128, or 256 for anything bigger"""
    # 5 tokens -> 16, 17 -> 32, 100 -> 128, 300 -> 256. We can't tune every M, so bucket them
    return min(triton.next_power_of_2(max(M, 16)), 256)

def _prune_linear_configs(configs, named_args, **kwargs):
    m_class, K = named_args["M_CLASS"], named_args["K"]
    G, H = kwargs.get("G", named_args.get("G")), kwargs.get("H", named_args.get("H"))
    def fits(c):
        bm = c.kwargs["BLOCK_M"]
        if not (bm <= m_class if m_class < 256 else bm >= 64):
            return False
        if "HB" in c.kwargs: # 4-bit
            return H % c.kwargs["HB"] == 0
        return K % c.kwargs["BLOCK_K"] == 0 and c.kwargs["BLOCK_K"] % G == 0
    return [c for c in configs if fits(c)] or configs[:1]

@triton.autotune(configs=[triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=st)
                          for bm in (16, 32, 64, 128) for bn in (16, 32, 64, 128) for bk in (128, 256)
                          for w in (4, 8) for st in (2, 3, 4)],
                 key=["N", "K", "M_CLASS", "G", "HAS_OFFSET", "FP8"],
                 prune_configs_by={"early_config_prune": _prune_linear_configs},
                 do_bench=lambda fn, quantiles: triton.testing.do_bench(fn, warmup=5, rep=20, quantiles=quantiles))
@triton.jit(do_not_specialize=["M", "M_CLASS"])
def _linear_q8_kernel(
    x_ptr,      # [M x K] activations (bf16), K contiguous
    q_ptr,      # [N x K] int8 weights (or FP8: e4m3 bytes)
    s_ptr,      # [N x K / G] fp16 scales
    o_ptr,      # [N x K / G] fp16 offsets (HAS_OFFSET only: w = scale * q + offset, e.g. Q5_K)
    y_ptr,      # [M x N] output
    M, N, K,
    stride_xm, stride_qn, stride_sn, stride_ym,
    M_CLASS,   
    G: tl.constexpr,            
    HAS_OFFSET: tl.constexpr,
    FP8: tl.constexpr,          # the bytes are e4m3 floats, not int8 (their scales carry a * 256)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """
    y = x @ dequant(q).T, we assume M is larger (2 or more tokens). Basically identical to the standard triton
    grouped matmul!
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    first_m = (pid // num_pid_in_group) * GROUP_M
    group_size = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % num_pid_in_group) % group_size
    pid_n = (pid % num_pid_in_group) // group_size

    # which chunk of tokens (M) and dimension (N) are we processing?
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok, n_ok = offs_m < M, offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    NG: tl.constexpr = BLOCK_K // G                    

    # all our offsets to the right chunk of M in our input x and N in our weights/scales/offsets
    offs_g = tl.arange(0, NG)
    x_rows = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    q_rows = q_ptr + offs_n[:, None].to(tl.int64) * stride_qn
    s_rows = s_ptr + offs_n[:, None].to(tl.int64) * stride_sn
    o_rows = o_ptr + offs_n[:, None].to(tl.int64) * stride_sn

    # accumulate in fp32, a sum of thousands of bf16 products would lose too much in bf16
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # no masks along K: _prune_linear_configs keeps K steps that divide K
    for k in tl.range(0, K, BLOCK_K):
        # Load this chunk of K
        q = tl.load(q_rows + (k + offs_k)[None, :], mask=n_ok[:, None], other=0)              
        a = tl.load(x_rows + (k + offs_k)[None, :], mask=m_ok[:, None], other=0.0)           
        s = tl.load(s_rows + (k // G + offs_g)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)   
        if FP8:
            b = q.to(tl.uint16)
            q = (((b & 0x7F) << 7) | ((b & 0x80) << 8)).to(tl.float16, bitcast=True)
        w = tl.reshape(q, (BLOCK_N, NG, G)).to(tl.float32) * s[:, :, None]
        if HAS_OFFSET:
            o = tl.load(o_rows + (k // G + offs_g)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
            w += o[:, :, None]

        # Main difference, we use tl.dot now!
        acc += tl.dot(a, tl.trans(tl.reshape(w, (BLOCK_N, BLOCK_K)).to(a.dtype)))

    tl.store(y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :],
             acc.to(y_ptr.dtype.element_ty), 
             mask=m_ok[:, None] & n_ok[None, :])
    
### As M gets larger, triton matmuls are slower than CUBLAS. It actually becomes cheaper
### to just dequantize the entire weight once, and then use standard cublas matmuls
### than it is it dequantize in register as we have been doing. Atleast on my A6000
### it seems the tipping point was about 1024 tokens, after which using CUBLAS was 15% faster. 
@triton.jit
def _dequant_q8_kernel(
    q_ptr, 
    s_ptr, 
    o_ptr, 
    w_ptr, 
    N, 
    stride_qn, 
    stride_sn, 
    stride_wn,
    G: tl.constexpr, 
    HAS_OFFSET: tl.constexpr, 
    FP8: tl.constexpr,
    BLOCK_N: tl.constexpr, 
    BLOCK_K: tl.constexpr
):
    # which chunk of the weight are we dequantizing?
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    n_ok = (offs_n < N)[:, None]
    rows = offs_n[:, None].to(tl.int64)

    # load weights
    q = tl.load(q_ptr + rows * stride_qn + offs_k[None, :], mask=n_ok, other=0)
    
    # dequantize
    if FP8:
        b = q.to(tl.uint16)
        q = (((b & 0x7F) << 7) | ((b & 0x80) << 8)).to(tl.float16, bitcast=True)
    NG: tl.constexpr = BLOCK_K // G
    offs_g = tl.program_id(1) * NG + tl.arange(0, NG)
    s = tl.load(s_ptr + rows * stride_sn + offs_g[None, :], mask=n_ok, other=0.0).to(tl.float32)
    w = tl.reshape(q, (BLOCK_N, NG, G)).to(tl.float32) * s[:, :, None]
    if HAS_OFFSET:
        w += tl.load(o_ptr + rows * stride_sn + offs_g[None, :], mask=n_ok, other=0.0).to(tl.float32)[:, :, None]

    # store dequant weights
    tl.store(w_ptr + rows * stride_wn + offs_k[None, :], 
             tl.reshape(w, (BLOCK_N, BLOCK_K)).to(w_ptr.dtype.element_ty), 
             mask=n_ok)

def dequantize_q8_into(w, q, scale, offset=None, fp8=False):
    N, K = q.shape
    G = K // scale.shape[1]
    BK = max(128, G)

    _dequant_q8_kernel[(triton.cdiv(N, 32), K // BK)](
        q, 
        scale, 
        offset if offset is not None else scale, 
        w, 
        N,
        q.stride(0), 
        scale.stride(0), 
        w.stride(0), 
        G=G,
        HAS_OFFSET=offset is not None, 
        FP8=fp8, 
        BLOCK_N=32, 
        BLOCK_K=BK
    )

    return w

def _dequant_matmul(x2, y, fill):
    """
    Perform the matmul a slice at a time, a full dequant may be too expensive so we
    do the matmul in chunks set by the worksapce
    """
    (M, K), N = x2.shape, y.shape[1]

    # the step size has to be atleast N
    # DEQUANT_SLICE // K is the raw number of rows that fit in the memory budget
    # and // 128 * 128 rounds down to a multiple of 128 to keep tiles tensorcore friendly
    # max(128, ...) is to never let it go below 128 rows (avoids tiny launch overhead dominated tiles)
    # and min(N, ...) never asks for more rows than actually exists
    # basically whats the biggest number of rows i can fit in my memory budget
    step = min(N, max(128, DEQUANT_SLICE // K // 128 * 128))
    buf = torch.empty(step, K, dtype=x2.dtype, device=x2.device)
    for r in range(0, N, step):
        rows = slice(r, min(r + step, N))
        w = fill(rows, buf[:rows.stop - r])
        torch.mm(x2, w.t(), out=y[:, rows])

def _as_rows(x):
    x2 = x.reshape(-1, x.shape[-1])
    return x2 if x2.stride(-1) == 1 else x2.contiguous()

def linear_q8(
    x: torch.Tensor, 
    q: torch.Tensor, 
    scale: torch.Tensor, 
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None, 
    offset: torch.Tensor | None = None, 
    fp8: bool = False
):
    shape = x.shape
    x2 = _as_rows(x)
    M, K = x2.shape
    N = q.shape[0]
    y = out if out is not None else torch.empty(M, N, dtype=x.dtype, device=x.device)

    # One token decode step uses the GEMV Kernel
    if M == 1 and bias is None:
        _gemv_q8_kernel[lambda META: (triton.cdiv(N, META["BLOCK_N"]),)](
            x2, q, scale, offset if offset is not None else scale, y, N, K, q.stride(0), scale.stride(0),
            HAS_OFFSET=offset is not None, QGROUP=K // scale.shape[1], FP8=fp8)
        return y if out is not None else y.view(*shape[:-1], N)

    # if we have a long prefill (more than DEQUANT_MIN_M) then we will use cublas
    if DEQUANT_MIN_M is not None and M >= DEQUANT_MIN_M:
        _dequant_matmul(x2, y, lambda rows, w: dequantize_q8_into(w, q[rows], scale[rows],
                                                                  offset[rows] if offset is not None else None, fp8))
        if bias is not None:
            y += bias

        return y if out is not None else y.view(*shape[:-1], N)

    # if less than DEQUANT_MIN_M but more than 1, then we use our tensor core path, dequantizing in register
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    _linear_q8_kernel[grid](x2, q, scale, offset if offset is not None else scale, y, M, N, K,
                            x2.stride(0), q.stride(0), scale.stride(0), y.stride(0), _linear_m_class(M),
                            G=K // scale.shape[1], HAS_OFFSET=offset is not None, FP8=fp8, GROUP_M=8)
    if bias is not None:
        y += bias

    return y if out is not None else y.view(*shape[:-1], N)

def _own(t: torch.Tensor) -> torch.Tensor:
    """
    t, or a copy if it's a view into something bigger. If we have some large matrix and get a slice
    of it as a view, then even if we delete the large matrix, it must remain as our slice still references
    it. If we only need a slice return a clone so there is no reference to the original. We can check this
    with the untyped_storage nbytes which checks the underlying reference
    """
    return t.clone() if t.untyped_storage().nbytes() != t.numel() * t.element_size() else t

def _col_range(cols, total, step):
    """
    column slices have to land on group boundaries
    """
    start, stop = cols.start or 0, cols.stop if cols.stop is not None else total
    assert start % step == 0 and stop % step == 0, f"quantized columns split mid-group ({start}:{stop}, groups of {step})"
    return start, stop

class Q8Weight:

    def __init__(self, q, scale, offset=None, fp8=False):
        self.q = q
        self.scale = scale
        self.offset = offset
        self.fp8 = fp8

    @property
    def shape(self):
        return self.q.shape

    def _apply(self, rows, groups=slice(None), cols=slice(None)):
        """
        Slices will let us pull the portion of the weights we want for things like tensor parallelism
        """
        return Q8Weight(self.q[rows, cols], self.scale[rows, groups],
                        self.offset[rows, groups] if self.offset is not None else None, self.fp8)

    def __getitem__(self, idx):
        
        if isinstance(idx, tuple):                      # [rows, cols]: columns in whole groups
            rows, cols = idx
            g = self.q.shape[1] // self.scale.shape[1]
            start, stop = _col_range(cols, self.q.shape[1], g)
            return self._apply(rows, slice(start // g, stop // g), slice(start, stop))
        
        return self._apply(idx)

    def own(self):
        return Q8Weight(_own(self.q), _own(self.scale), _own(self.offset) if self.offset is not None else None, self.fp8)

    def pack(self):
        return self

    def same_format(self, other):
        """
        sanity check, that both self and other are the same, have the same group size, and both or neither have
        an offset. we cant do ops between different types basically
        """
        return (isinstance(other, Q8Weight) and other.scale.shape[1] == self.scale.shape[1]
                and (other.offset is None) == (self.offset is None) and other.fp8 == self.fp8) 

    def cat(self, other):
        """
        concat two weights (and their cooresponding scales and offsets)
        """
        return Q8Weight(torch.cat([self.q, other.q]), torch.cat([self.scale, other.scale]),
                        torch.cat([self.offset, other.offset]) if self.offset is not None else None, self.fp8)

    def dequantize(self, dtype = torch.bfloat16):
        if self.fp8:
            # e4m3 values times their scale, with the extra 256 factor
            return _rowwise(lambda q, s: (q.view(torch.float8_e4m3fn).float()
                                          * (s.float() / 256).repeat_interleave(q.shape[-1] // s.shape[-1], -1)
                                          ).to(dtype), self.q, self.scale)
        return dequantize_q8_0(self.q, self.scale, dtype, offset=self.offset)

    def linear(self, x, out=None):
        return linear_q8(x, self.q, self.scale, out=out, offset=self.offset, fp8=self.fp8)

class QLinear(nn.Module):
    """
    nn.Linear with quantized weights (--quantize q8_0 or GGUF) as row segments. 

    A challenge is we fused QKV together in a forward pass, but later we will see that 
    GGUF Q4_K_M files have Q and K in Q4_K but V in Q6_K. So each segment needs to keep
    its own format and kernel and write its own slice of the output correctly!
    """

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

        self.segments = []

    def set_rows(self, start, end, w):
        assert w.shape == (end - start, self.in_features), f"{w.shape} into rows {start}:{end} x {self.in_features}"
        self.segments = sorted(
            [sg for sg in self.segments if sg[0] != start] + [(start, end, w.own().pack())], key=lambda sg: sg[0]
        )

    def rows_filled(self):
        """total rows that are filled by the segments"""
        return sum(end - start for start, end, _ in self.segments)

    def merge_segments(self):
        """
        After loading, glue neighbouring segments of the same format into one, so a fused q/k/v (or
        gate/up) that's all one format runs as one kernel again instead of three narrow ones
        """
        merged = []
        for start, end, w in self.segments:
            if merged and merged[-1][1] == start and merged[-1][2].same_format(w):
                merged[-1] = (merged[-1][0], end, merged[-1][2].cat(w))
            else:
                merged.append((start, end, w))
        self.segments = merged

    def forward(self, x):
        if len(self.segments) == 1 and self.rows_filled() == self.out_features:
            y = self.segments[0][2].linear(x)
        else:
            # otherwise each segment runs its own kernel and writes its own columns of y
            x2 = x.reshape(-1, x.shape[-1])
            ### rows no segment covers stay zero
            y = (x2.new_empty if self.rows_filled() == self.out_features else x2.new_zeros)(x2.shape[0], self.out_features)
            for start, end, w in self.segments:
                w.linear(x2, out=y[:, start:end])
            y = y.view(*x.shape[:-1], self.out_features)
        return y if self.bias is None else y + self.bias

def decode_fp8(weight: torch.Tensor, weight_scale_inv: torch.Tensor) -> Q8Weight:
    N, K = weight.shape
    assert K % FP8_BLOCK == 0, f"{K} columns isn't whole blocks of {FP8_BLOCK}"
    scale = weight_scale_inv.float().repeat_interleave(FP8_BLOCK, 0)[:N]
    return Q8Weight(weight.view(torch.uint8), (scale * 256).half(), fp8=True)

def _dequantize_fp8_rows(q, scale, dtype):
    """dequantize_fp8 on a [rows, K] chunk"""
    group = q.shape[-1] // scale.shape[-1]
    return (q.view(torch.float8_e4m3fn).float() * (scale.float() / 256).repeat_interleave(group, -1)).to(dtype)

def dequantize_fp8(q, scale, dtype=torch.bfloat16):
    return _rowwise(_dequantize_fp8_rows, q, scale, dtype=dtype)

# To unpack these weights you need to understand the formats in how they are stored
# take a look at demo/kquant_numpy.py first to see how these different formats are written
# or this will make no sense!
def _k_scale_min(b):
    """
    Q4_K / Q5_K block header: fp16 d, fp16 dmin, then 12 bytes packing eight 6-bit scales and eight 6-bit mins
    """
    # the two block level numbers, reinterpreting their bytes as fp16
    d = b[..., 0:2].contiguous().view(torch.float16).float()
    dmin = b[..., 2:4].contiguous().view(torch.float16).float()

    # sc[0..3] are whole in the low bits, sc[4..7] are put back together from their two pieces.
    # m is the same one column over
    s = b[..., 4:16].int()
    sc = torch.cat([s[..., 0:4] & 63, (s[..., 8:12] & 15) | ((s[..., 0:4] >> 6) << 4)], -1)
    m = torch.cat([s[..., 4:8] & 63, (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)], -1)

    # the two levels multiply into one plain fp16 per group, which is all our kernels want
    return (d * sc).half(), (-dmin * m).half()

def _unpack_q4_k_rows(raw):

    # [..., bytes] -> [..., blocks, 144], then read the scales out of every block's header
    b = raw.view(*raw.shape[:-1], -1, 144)
    scale, offset = _k_scale_min(b)

    # the values, with the headers cut out so they're one long row of bytes
    qs = b[..., 16:144].reshape(*raw.shape[:-1], -1)
    return qs.contiguous(), scale.reshape(*raw.shape[:-1], -1), offset.reshape(*raw.shape[:-1], -1)

def unpack_q4_k(raw):
    return _rowwise(_unpack_q4_k_rows, raw)

def _unpack_q5_k_rows(raw):
    # same header as Q4_K
    b = raw.view(*raw.shape[:-1], -1, 176)
    scale, offset = _k_scale_min(b)

    qh = b[..., 16:48].int().unsqueeze(-2)                       # [..., 1, 32]
    qs = b[..., 48:176].int().view(*b.shape[:-1], 4, 32)         # four 64-weight chunks

    # which bit of qh each chunk's low group uses: 0, 2, 4, 6. [1] broadcasts it across the 32 bytes
    bit = torch.arange(4, device=raw.device).view(4, 1) * 2

    # each 5-bit q is its nibble + its bit from qh in the 16s place
    lo = (qs & 15) + (((qh >> bit) & 1) << 4)
    hi = (qs >> 4) + (((qh >> (bit + 1)) & 1) << 4)

    # [..., 4 chunks, 2 groups, 32 weights] flattens into plain weight order: chunk 0's low group,
    # chunk 0's high group, chunk 1's low group... int8 is wider than we need but our kernel reads it
    q = torch.stack([lo, hi], dim=-2).reshape(*raw.shape[:-1], -1).to(torch.int8)

    return q, scale.reshape(*raw.shape[:-1], -1), offset.reshape(*raw.shape[:-1], -1)

def unpack_q5_k(raw):
    return _rowwise(_unpack_q5_k_rows, raw)

def _unpack_q6_k_rows(raw):

    # [..., blocks, 210] and then split into the two 128-weight halves of each block
    b = raw.view(*raw.shape[:-1], -1, 210)
    ql = b[..., 0:128].view(*b.shape[:-1], 2, 64).int()
    qh = b[..., 128:192].view(*b.shape[:-1], 2, 32).int()
    sc = b[..., 192:208].contiguous().view(torch.int8).float()
    d = b[..., 208:210].contiguous().view(torch.float16).float()

    # the first and second 32 bytes of ql, see the table above
    lo_a, lo_b = ql[..., :32], ql[..., 32:]

    # stack into [..., 2 halves, 4 runs, 32 weights], which flattens into plain weight order
    q = torch.stack([(lo_a & 15) | ((qh & 3) << 4),            # each 128-weight half: four runs of 32
                     (lo_b & 15) | (((qh >> 2) & 3) << 4),
                     (lo_a >> 4) | (((qh >> 4) & 3) << 4),
                     (lo_b >> 4) | (((qh >> 6) & 3) << 4)], dim=-2) - 32
    q = q.reshape(*raw.shape[:-1], -1).to(torch.int8)

    # the two levels multiply into one plain fp16 per 16 weights
    scale = (d * sc).half().reshape(*raw.shape[:-1], -1)

    return q, scale

def unpack_q6_k(raw):
    return _rowwise(_unpack_q6_k_rows, raw)

def _dequantize_q4_k_rows(qs, scale, offset, dtype=torch.bfloat16, half = 32):
    """
    the weights in dtype from the 4bit layout. Every byte is 8 bits, packing 2 separate 4bit
    weights inside it that need to be dequantized
    """

    # lets say one row of K = 128 weights with half=32, then
    #   qs     [1, 64]  bytes, two weights per byte (2 sets of 4 bits in 8 bits)
    #   scale  [1, 4]   one fp16 per 32 weights, and offset the same
    # first we chunk it up. Each chunk of 2 * half = 64 weights, byte l holds weight l and half + l
    # so weights 0,32 and then 1,33, etc...
    q = qs.view(*qs.shape[:-1], -1, half).int()                # per 2 * half weights: half bytes
    
    # split every byte into its two weights, q & 15 is low 4 bits, q >> 4 is the high 4
    # stack(dim=-1) puts them side by side as a new "which half is it" dimension
    # this gives us [..., chunks, half] -> [..., chunks, 2, half] and then we reshape
    # to flatten back into one row so its the plain weight order
    # chunk 0 low (w0-31), chunk 0 high (w32-63), chunk 1 low (w64-95), chunk 1 high (w96-127)
    # .float() is because we will multiply by fp16 scales, fp32 reduces our additional precision loss
    q = torch.stack([q & 15, q >> 4], dim=-2).reshape(*qs.shape[:-1], -1).float()

    # check our group size   
    G = q.shape[-1] // scale.shape[-1]                        

    # scale the data and return
    return (q * scale.float().repeat_interleave(G, -1) + offset.float().repeat_interleave(G, -1)).to(dtype)

def dequantize_q4_k(qs, scale, offset, dtype=torch.bfloat16, half=32):
    return _rowwise(_dequantize_q4_k_rows, qs, scale, offset, dtype=dtype, half=half)

@triton.autotune(configs=[triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w)
                          for bn in (8, 16, 32, 64) for bk in (256, 512, 1024) for w in (2, 4, 8)],
                 key=["N", "K", "G", "H"],
                 prune_configs_by={"early_config_prune": _prune_gemv_configs},
                 do_bench=lambda fn, quantiles: triton.testing.do_bench(fn, warmup=5, rep=20, quantiles=quantiles))
@triton.jit
def _gemv_q4k_kernel(
    x_ptr, # [K] bf16/fp16 this tokens activations
    q_ptr, # [N, K/2] uint8 the 4 bit weights, two weights per byte
    s_ptr, # [N, K/G] fp16 one scale per G weights along each row
    o_ptr, # [N, K/G] fp16 one offset per G weights
    y_ptr, # [N] bf16, where we will write our output to
    N,     
    K,
    stride_qn, 
    stride_sn,
    G: tl.constexpr, # weights per scale: 32 (Q4_K), 128 (GPTQ / AWQ)
    H: tl.constexpr, # half a chunk, a chunk is 2H weights in H bytes
    SUB: tl.constexpr, # min(G, H): the weights of a half that share one scale
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    One token GEMV: Y = dequant(w) @ x
    
        x : [K]           bf16/fp16 activations of a single token
        q : [N, K//2]     uint8 packed 4-bit weights
        s : [N, K//G]     fp16 per-group scales
        o : [N, K//G]     fp16 per-group offsets
        y : [N]           bf16/fp16 outputs

    quantization: w = s * q + o
    packing (per chunk of 2H weights stored in H bytes)
    grouping: every G consecutive weights share one (s, o)
    H is the packing half chunk size
    SUB = min(G, H) so the innermost slice always stays within one group and inside a half chunk
    """
    # this programs BLOCK_N output rows
    pid = tl.program_id(0)  
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N) # [BLOCK_N]
    n_ok = offs_n < N # [BLOCK_N]

    # Tile shape inside one BLOCK_K step
    #   C = number of chunks (each chunk = 2H weights = H bytes)
    #   NS = number of slices per half (each slice shares one scale)
    #   SUB = width of a slice
    C: tl.constexpr = BLOCK_K // (2 * H) # chunks per step     example: 512 / 256 = 2
    NS: tl.constexpr = H // SUB # slices per half     example: 128 / 32 = 4

    # Broadcastable indices for the three axes
    offs_c = tl.arange(0, C)[:, None, None] # [C, 1, 1]    which chunk
    offs_s = tl.arange(0, NS)[None, :, None] # [1, NS, 1]   which slice of the half
    offs_l = tl.arange(0, SUB)[None, None, :] # [1, 1, SUB]  which position in the slice

    # Mapping (chunk, slice, lane) -> byte offset inside the step and -> logical weight index of the low nibble
    byte = offs_c * H + offs_s * SUB + offs_l # [C, NS, SUB] byte within the step
    elem = offs_c * 2 * H + offs_s * SUB + offs_l # [C, NS, SUB], high nibble is +H

    # the first weight of every slice, used to compute its group index
    first = tl.reshape(tl.arange(0, C)[:, None] * 2 * H + tl.arange(0, NS)[None, :] * SUB, (C, NS)) 

    # Base pointers for the rows this program owns
    q_rows = q_ptr + offs_n[:, None, None, None].to(tl.int64) * stride_qn    # [BN, 1, 1, 1]
    s_rows = s_ptr + offs_n[:, None, None].to(tl.int64) * stride_sn          # [BN, 1, 1]
    o_rows = o_ptr + offs_n[:, None, None].to(tl.int64) * stride_sn          # [BN, 1, 1]

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32) # [BN] fp32: each row's running dot product
    
    # for each block of K
    for k in range(0, K, BLOCK_K):

        # load the packed bytes for this step
        b = tl.load(
            q_rows + (k // 2 + byte)[None],
            mask=n_ok[:, None, None, None],
            other=0,
        )

        # Unpack nibbles and promote to float
        lo = (b & 15).to(tl.float32) # [BN, C, NS, SUB] low nibbles
        hi = (b >> 4).to(tl.float32) # [BN, C, NS, SUB] high nibbles

        # which group does this slice belong to?
        g_lo = ((k + first) // G)[None]
        g_hi = ((k + first + H) // G)[None] # move over by H for high always

        # load the matching scales and offsets 
        s_lo = tl.load(s_rows + g_lo, mask=n_ok[:, None, None], other=0.0).to(tl.float32)
        s_hi = tl.load(s_rows + g_hi, mask=n_ok[:, None, None], other=0.0).to(tl.float32)
        o_lo = tl.load(o_rows + g_lo, mask=n_ok[:, None, None], other=0.0).to(tl.float32)
        o_hi = tl.load(o_rows + g_hi, mask=n_ok[:, None, None], other=0.0).to(tl.float32)

        # load the cooresponding H
        x_lo = tl.load(x_ptr + k + elem).to(tl.float32)      # [C, NS, SUB]
        x_hi = tl.load(x_ptr + k + H + elem).to(tl.float32)  # [C, NS, SUB]

        # Fused dequantized partial sum over each slice of SUB elements:
        #   sum_i x_i * (s * q_i + o)  =  s * sum(q_i * x_i)  +  o * sum(x_i)
        # We never materialize the dequantized weights.
        per = (
            s_lo * tl.sum(lo * x_lo[None], axis=3)           # [BN, C, NS]
          + s_hi * tl.sum(hi * x_hi[None], axis=3)
          + o_lo * tl.sum(x_lo, axis=2)[None]
          + o_hi * tl.sum(x_hi, axis=2)[None]
        )

        # accumulate on both dimensions
        acc += tl.sum(tl.sum(per, axis=2), axis=1)

    tl.store(
        y_ptr + offs_n,
        acc.to(y_ptr.dtype.element_ty),
        mask=n_ok,
    )

def repack_q4(qs, half_from, half_to):
    """
    Repack a 4but weight tensor from one chunk size to another. The logical 4bit values arent changed
    its just how its laid out is changed

    The setup is the same, that a chunk of 2*H weights is stored in H bytes. Byte j holds both
    weight j weight H + j. 

    The Q4_K files are stored with H=32. But this means we are a bit limited. For example:

        H = 32
            32 consecutive bytes yield:
                low -> w[0:32]
                hi -> w[32:64]

            each half is only 32 elements long

        H = 128
            128 consecutive bytes yield:
                low -> w[0:128]
                hi -> w[128:256]

        by loading more at once, we get better transactions (there are consecutive in memory and are
        organized into fewer larger memory transactions rather than many smaller) and then each of those
        actual matmuls are more work that the Tensor cores can better take advantage of

    GPTQ and AWQ are already chunks of 128 so nothing to change there!
    """
    # Treat every leading dimension as a row.
    # The last dimension of qs is in bytes; K is the true number of weights.
    rows, K = qs.shape[:-1], qs.shape[-1] * 2

    # View the packed bytes as old-sized chunks. shape: (..., num_old_chunks, half_from)
    b = qs.view(*rows, K // (2 * half_from), half_from)

    # Unpack to a flat sequence of 4-bit values (0..15) in natural weight order.
    # Inside an old chunk the low nibbles are the first half_from weights
    # and the high nibbles are the next half_from weights.
    # Concatenating them restores sequential order for that chunk.
    # shape after reshape: (..., K)
    w = torch.cat([b & 15, b >> 4], dim=-1).reshape(*rows, K)

    # Re-view into new-sized chunks, split into the two halves that will
    # share bytes.
    # shape: (..., num_new_chunks, 2, half_to)
    # [..., 0, :] = first half_to weights of each new chunk
    # [..., 1, :] = second half_to weights of each new chunk
    w = w.view(*rows, K // (2 * half_to), 2, half_to)

    # Pack again: low half in the low nibble, high half shifted into the
    # high nibble. Both sides are in 0..15 so they never overlap.
    # Final shape: (..., K // 2)
    return (w[..., 0, :] | (w[..., 1, :] << 4)).reshape(*rows, K // 2).contiguous()

@triton.autotune(configs=[triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "HB": hb}, num_warps=w, num_stages=st)
                          for bm in (16, 32, 64, 128) for bn in (32, 64, 128) for hb in (32, 64, 128)
                          for w in (4, 8) for st in (2, 3, 4)],
                 key=["N", "K", "M_CLASS", "G", "H"],
                 prune_configs_by={"early_config_prune": _prune_linear_configs},
                 do_bench=lambda fn, quantiles: triton.testing.do_bench(fn, warmup=5, rep=20, quantiles=quantiles))
@triton.jit(do_not_specialize=["M", "M_CLASS"])
def _linear_q4_kernel(
    x_ptr, 
    q_ptr, 
    s_ptr, 
    o_ptr, 
    y_ptr,
    M, 
    N, 
    K,
    stride_xm, 
    stride_qn, 
    stride_sn, 
    stride_ym,
    M_CLASS,
    G: tl.constexpr,            # weights per scale (32 for Q4_K, 128 for GPTQ/AWQ)
    H: tl.constexpr,            # half-chunk size (128 after packing)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HB: tl.constexpr,           # bytes processed per K-step (autotuned)
    GROUP_M: tl.constexpr,
):
    """
    y = x @ W.T   (tensor-core path for 2+ tokens)
    x : [M, K]           bf16 activations, K-contiguous
    q : [N, K//2]        uint8 packed 4-bit weights
    s : [N, K//G]        fp16 per-group scales
    o : [N, K//G]        fp16 per-group offsets
    y : [M, N]           output
    """

    # Same grouped matmul logic
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    first_m = (pid // num_pid_in_group) * GROUP_M
    group_size = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % num_pid_in_group) % group_size
    pid_n = (pid % num_pid_in_group) // group_size

    # Token rows (m) and output rows (n) owned by this program
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok = offs_m < M
    n_ok = offs_n < N

    # Byte offsets inside one HB-byte step
    offs_b = tl.arange(0, HB)

    # Base pointers for the rows this tile touches
    x_rows = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm   # [BM, 1]
    q_rows = q_ptr + offs_n[:, None].to(tl.int64) * stride_qn   # [BN, 1]
    s_rows = s_ptr + offs_n[:, None].to(tl.int64) * stride_sn   # [BN, 1]
    o_rows = o_ptr + offs_n[:, None].to(tl.int64) * stride_sn   # [BN, 1]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # walk the packed weight rows, HB bytes at a time
    for jb in tl.range(0, K//2, HB):

        # Locate the current HB-byte step inside its chunk.
        #
        # A chunk is H bytes / 2H weights:
        #   chunk c occupies bytes [c*H, (c+1)*H)
        #                and weights [c*2*H, (c+1)*2*H)
        #
        # Because HB divides H, the step never crosses a chunk boundary, so:
        #   c = jb // H # which chunk
        #   offset_in_chunk = jb - c * H # byte offset inside that chunk (0 .. H-1)
        #
        # Inside a chunk, byte j holds:
        #   low  nibble = weight (c*2*H + j)
        #   high nibble = weight (c*2*H + H + j)
        #
        # Therefore the first low-nibble weight of this step is
        #   lo0 = c*2*H + (jb - c*H)
        # and the matching high-nibble weights begin at lo0 + H.
        c = jb // H
        lo0 = c * 2 * H + (jb - c * H)

        # load the packed bytes and the two contiguous activations they pair with
        b = tl.load(q_rows + (jb + offs_b)[None, :], mask=n_ok[:, None], other=0) # [BN, HB] uint8
        a_lo = tl.load(x_rows + (lo0 + offs_b)[None, :], mask=m_ok[:, None], other=0.0) # [BM, HB]
        a_hi = tl.load(x_rows + (lo0 + H + offs_b)[None, :], mask=m_ok[:, None], other=0.0) # [BM, HB]

        # dequantize the two halves to bf16 in registers with w = q * scale + offset. remember, we have
        # a single scale / offset per group of G elements. If our whole HB slice is within a group G, 
        # we can just do it all at once
        if G >= HB:
            # The whole HB-slice lies inside a single group.
            # (HB divides G and lo0 is a multiple of HB, so all HB weights
            # share the group lo0 // G.)
            s_lo = tl.load(s_rows + lo0 // G, mask=n_ok[:, None], other=0.0).to(tl.float32)   # [BN, 1]
            s_hi = tl.load(s_rows + (lo0 + H) // G, mask=n_ok[:, None], other=0.0).to(tl.float32)
            o_lo = tl.load(o_rows + lo0 // G, mask=n_ok[:, None], other=0.0).to(tl.float32)
            o_hi = tl.load(o_rows + (lo0 + H) // G, mask=n_ok[:, None], other=0.0).to(tl.float32)

            # unpack and dequant
            lo = ((b & 15).to(tl.float32) * s_lo + o_lo).to(a_lo.dtype)    # [BN, HB]
            hi = ((b >> 4).to(tl.float32) * s_hi + o_hi).to(a_hi.dtype)

        else:
            # Several groups fall inside the HB-slice.
            # Reshape [BN, HB] -> [BN, NG, G], scale each group, then flatten.
            NG: tl.constexpr = HB // G
            g = tl.arange(0, NG)
            s_lo = tl.load(s_rows + (lo0 // G + g)[None, :],
                           mask=n_ok[:, None], other=0.0).to(tl.float32)   # [BN, NG]
            s_hi = tl.load(s_rows + ((lo0 + H) // G + g)[None, :],
                           mask=n_ok[:, None], other=0.0).to(tl.float32)
            o_lo = tl.load(o_rows + (lo0 // G + g)[None, :],
                           mask=n_ok[:, None], other=0.0).to(tl.float32)
            o_hi = tl.load(o_rows + ((lo0 + H) // G + g)[None, :],
                           mask=n_ok[:, None], other=0.0).to(tl.float32)

            lo = tl.reshape(
                tl.reshape((b & 15).to(tl.float32), (BLOCK_N, NG, G)) * s_lo[:, :, None] + o_lo[:, :, None],
                (BLOCK_N, HB),
            ).to(a_lo.dtype)

            hi = tl.reshape(
                tl.reshape((b >> 4).to(tl.float32), (BLOCK_N, NG, G)) * s_hi[:, :, None] + o_hi[:, :, None],
                (BLOCK_N, HB),
            ).to(a_hi.dtype)

        # Two tensor-core dots per step
        acc += tl.dot(a_lo, tl.trans(lo))
        acc += tl.dot(a_hi, tl.trans(hi))

    tl.store(
        y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=m_ok[:, None] & n_ok[None, :],
    )

@triton.jit
def _dequant_q4_kernel(
    qs_ptr, 
    s_ptr, 
    o_ptr, 
    w_ptr,
    N, 
    stride_qn, 
    stride_sn, 
    stride_wn,
    G: tl.constexpr,          # weights per scale
    H: tl.constexpr,          # half-chunk size (bytes per chunk)
    BLOCK_N: tl.constexpr,    # rows per program
    HB: tl.constexpr,         # bytes processed per program (must divide H)
):
    """
    Materialize the full precision weight matrix from the 4bit layout

        w[n, k] = scale[n, k//G] * q[n, k] + offset[n, k//G]

    where q is the 4 but value stored in the packed byte array

    grid is (blocks of BLOCK_N rows x runs of HB bytes along each row)

    """

    # get the chunk of N this pid is responsible for
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = (offs_n < N)[:, None]                       # [BN, 1]
    rows = offs_n[:, None].to(tl.int64)                # [BN, 1]

    # get the starting point of the bytes this pid is responsible for
    jb = tl.program_id(1) * HB  # first byte of this run
    c = jb // H # which chunk are we processing

    b = tl.load(
        qs_ptr + rows * stride_qn + jb + tl.arange(0, HB)[None, :],
        mask=n_ok,
        other=0,
    )

    # Number of groups spanned by one half (HB weights).
    NG: tl.constexpr = HB // G if G < HB else 1

    # two passes over the same bytes
    for hi in tl.static_range(2):

        # c * 2 * H puts us at the weight index this chunk refers to
        # jb - c*H is the offset inside this chunk
        # hi * H is + 0 if hi = 0 or +H if hi = 1 depending on which pass
        k0 = c * 2 * H + (jb - c * H) + hi * H

        # unpack based on which loop we are on

        v = ((b >> (4 * hi)) & 15).to(tl.float32)
        if G >= HB:
            # one group for all of them (HB divides G, and the run starts on a multiple of HB)
            s = tl.load(s_ptr + rows * stride_sn + k0 // G, mask=n_ok, other=0.0).to(tl.float32)   # [BN, 1]
            o = tl.load(o_ptr + rows * stride_sn + k0 // G, mask=n_ok, other=0.0).to(tl.float32)
            w = v * s + o # [BN, HB]
        else:
            # NG groups: view the run as [BN, NG, G], give each group its scale and offset, flatten
            offs_g = k0 // G + tl.arange(0, NG)
            s = tl.load(s_ptr + rows * stride_sn + offs_g[None, :], mask=n_ok, other=0.0).to(tl.float32)   # [BN, NG]
            o = tl.load(o_ptr + rows * stride_sn + offs_g[None, :], mask=n_ok, other=0.0).to(tl.float32)
            w = tl.reshape(tl.reshape(v, (BLOCK_N, NG, G)) * s[:, :, None] + o[:, :, None], (BLOCK_N, HB)) # [BN, HB]

        tl.store(
            w_ptr + rows * stride_wn + k0 + tl.arange(0, HB)[None, :],
            w.to(w_ptr.dtype.element_ty),
            mask=n_ok,
        )
def dequantize_q4_into(
    w,
    qs,
    scale,
    offset,
    half,
):
    """
    Write the full-precision matrix w [N, K] from the 4-bit layout
    in a single GPU pass.
    """
    N, K = qs.shape[0], qs.shape[1] * 2
    HB = min(half, 64)                                 # bytes per program along K
    _dequant_q4_kernel[(triton.cdiv(N, 32), (K // 2) // HB)](
        qs, scale, offset, w,
        N,
        qs.stride(0), scale.stride(0), w.stride(0),
        G=K // scale.shape[1],
        H=half,
        BLOCK_N=32,
        HB=HB,
    )
    return w
    
def linear_q4k(
        x, 
        qs, 
        scale, 
        offset,
        out = None,
        half = 32
):
    """
    run linear q4 kernels based on input shape
    """
    shape = x.shape
    x2 = _as_rows(x)
    M, K = x2.shape
    N = qs.shape[0]
    G = K // scale.shape[1]
    y = out if out is not None else torch.empty(M, N, dtype=x.dtype, device=x.device)

    # same three paths as linear_q8: one token to the GEMV kernel, long prefills to dequantize +
    # cuBLAS, the rest to tensor cores
    if M == 1:
        _gemv_q4k_kernel[lambda META: (triton.cdiv(N, META["BLOCK_N"]),)](
            x2, qs, scale, offset, y, N, K, qs.stride(0), scale.stride(0), G=G, H=half, SUB=min(G, half))
        return y if out is not None else y.view(*shape[:-1], N)
    if DEQUANT_MIN_M is not None and M >= DEQUANT_MIN_M:
        _dequant_matmul(x2, y, lambda rows, w: dequantize_q4_into(w, qs[rows], scale[rows], offset[rows], half))
        return y if out is not None else y.view(*shape[:-1], N)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    _linear_q4_kernel[grid](x2, qs, scale, offset, y, M, N, K,
                            x2.stride(0), qs.stride(0), scale.stride(0), y.stride(0), _linear_m_class(M),
                            G=G, H=half, GROUP_M=8)
    return y if out is not None else y.view(*shape[:-1], N)

class Q4KWeight:

    # REPACKING Q4 weights from 32 to 128, we could repack to other sizes (64, 256), but this is probably fine
    PACKED_HALF = 128

    def __init__(self, qs, scale, offset, half = 32):
        self.qs, self.scale, self.offset, self.half = qs, scale, offset, half

    @property
    def shape(self):
        return torch.Size((self.qs.shape[0], self.qs.shape[1] * 2))

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            rows, cols = idx
            g = self.shape[1] // self.scale.shape[1]
            start, stop = _col_range(cols, self.shape[1], max(2 * self.half, g))
            return Q4KWeight(self.qs[rows, start // 2:stop // 2], self.scale[rows, start // g:stop // g],
                             self.offset[rows, start // g:stop // g], self.half)
        return Q4KWeight(self.qs[idx], self.scale[idx], self.offset[idx], self.half)

    def own(self):
        return Q4KWeight(_own(self.qs), _own(self.scale), _own(self.offset), self.half)

    def pack(self):
        h = self.PACKED_HALF
        if self.half == h or self.shape[1] % (2 * h):
            return self
        return Q4KWeight(repack_q4(self.qs, self.half, h), self.scale, self.offset, h)

    def same_format(self, other) -> bool:
        return (isinstance(other, Q4KWeight) and other.half == self.half
                and other.scale.shape[1] == self.scale.shape[1])

    def cat(self, other):
        return Q4KWeight(torch.cat([self.qs, other.qs]), torch.cat([self.scale, other.scale]),
                         torch.cat([self.offset, other.offset]), self.half)

    def dequantize(self, dtype = torch.bfloat16):
        return dequantize_q4_k(self.qs, self.scale, self.offset, dtype, half=self.half)

    def linear(self, x, out=None):
        return linear_q4k(x, self.qs, self.scale, self.offset, out=out, half=self.half)

class TensorFile:
    """
    A stand-in for a safetensors handle over tensors already in memory, so load_shard and the
    loading code below slice and place them exactly as they would a checkpoint's
    """
    class _Slice:
        def __init__(self, t): 
            self.t = t

        def get_shape(self): 
            return list(self.t.shape)
        
        def __getitem__(self, idx): 
            return self.t[idx]

    def __init__(self, tensors: dict): 
        self.tensors = tensors
    
    def keys(self): 
        return self.tensors.keys()
    
    def get_tensor(self, key): 
        return self.tensors[key]

    def get_slice(self, key): 
        return self._Slice(self.tensors[key])

def read_gguf(path: str):
    """
    Yield (Hugging Face name, kind, tensors) for every tensor of a GGUF file, on the GPU:
    """
    from gguf import GGUFReader
    import numpy as np

    # big files come split: name-00001-of-00003.gguf, ... read every part
    if m := re.search(r"-\d{5}-of-(\d{5})\.gguf$", path):
        parts = [path[:m.start()] + f"-{i:05d}-of-{m[1]}.gguf" for i in range(1, int(m[1]) + 1)]
    else:
        parts = [path]
    readers = [GGUFReader(p) for p in parts]

    # the file's own metadata, only needed for the Llama row reorder further down
    meta = readers[0].fields
    arch = meta["general.architecture"].contents()
    heads = {"attn_q": meta[f"{arch}.attention.head_count"].contents(),
             "attn_k": meta[f"{arch}.attention.head_count_kv"].contents()}

    for t in (t for r in readers for t in r.tensors):
        kind = t.tensor_type.name
        raw = torch.from_numpy(np.array(t.data)).cuda()          # quantized: [..., n_blocks * block bytes]

        ### turn the bytes into a tensor we can use, depending on the format
        if kind == "Q8_0":
            # [..., blocks, 34]: the first 2 bytes of a block are its scale, and the other 32 its values
            blocks = raw.view(*raw.shape[:-1], -1, 34)
            w = Q8Weight(blocks[..., 2:].contiguous().view(torch.int8).reshape(*raw.shape[:-1], -1),
                         blocks[..., :2].contiguous().view(torch.float16)[..., 0])
        elif kind == "Q6_K":
            w = Q8Weight(*unpack_q6_k(raw))
        elif kind == "Q5_K":
            w = Q8Weight(*unpack_q5_k(raw))
        elif kind == "Q4_K":
            w = Q4KWeight(*unpack_q4_k(raw))
        elif kind in ("F32", "F16", "BF16"):
            w = raw.view(torch.bfloat16) if kind == "BF16" else raw  # numpy has no bf16: raw uint16
        else:
            raise ValueError(f"{t.name}: GGUF type {kind} isn't supported yet "
                             f"(F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K are: Q8_0, Q6_K, Q5_K_M and Q4_K_M files)")
        del raw

        ### per layer tensors are named blk.{layer}.{name}.weight
        m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", t.name)

        ### llama.cpp reorders q and k rows for Llama models
        ### https://github.com/ggml-org/llama.cpp/blob/9048bad8d6e3a0f9f1726e238e451181c7e02613/conversion/llama.py#L177
        if arch == "llama" and m and m[2] in heads:
            idx = torch.arange(w.shape[0], device="cuda").reshape(heads[m[2]], -1, 2).swapaxes(1, 2).reshape(-1)
            w = w[idx]

        ### experts are one stacked tensor per layer in a GGUF [E, N, K], in the file's own format
        ### (Q8Weight / Q4KWeight index their first dim, so w[e] is expert e); serve.load_model takes
        ### them apart and SparseMoE keeps them as they are
        if m and m[2] in GGUF_EXPERT_NAMES:
            yield f"model.layers.{m[1]}.mlp.experts.{GGUF_EXPERT_NAMES[m[2]]}", "experts", w
            continue
        if t.name == "rope_freqs.weight":       # Llama-3 RoPE scaling, which we compute from config.json
            continue

        ### everything else gets its Hugging Face name, then loads just like a checkpoint tensor
        name = f"model.layers.{m[1]}.{GGUF_LAYER_NAMES[m[2]]}.weight" if m and m[2] in GGUF_LAYER_NAMES \
            else GGUF_OTHER_NAMES.get(t.name, t.name)
        yield name, "dense", w

# Huggingface also provides quantizations outside of GGUF (AWQ / GPTQ). The only difference between what we have
# done so far and these formats is they use w = scale * (q - zero), with q from 0 to 15, and one scale and zero
# per group of 128 weights. Our layout uses w = scale * q + offset. These are the same thing as long as we set
# offset = -scale * zero.  
def _nibbles_rows(x, nibble=range(8)):
    """
    unpack 8 4bit values from every int32. 

        Input: [R x C]
        output: [R x 8C] values in 0...15
    
    Example:
        x = 0x76543210
        nibbles 7 6 5 4 3 2 1 0 hold the values 7 6 5 4 3 2 1 0

    The nibble argument is a permutation that says where value j lives:
        GPTQ   range(8)                  value j in nibble j
               shifts = 0 4 8 12 16 20 24 28

        AWQ    (0,4,1,5,2,6,3,7)         value j in nibble nibble[j]
               shifts = 0 16 4 20 8 24 12 28

    Per int32 (t is a chunk of rows):
        t[..., None]     [R, C, 1]   broadcast axis for the 8 shifts
        >> shifts        [R, C, 8]   each nibble moved into bits 0-3
        & 15             [R, C, 8]   keep only those 4 bits
        .to(uint8)       [R, C, 8]   one byte per value, 0..15
        .flatten(-2)     [R, 8C]     the eight values side by side

    A temporary [R x C x 8] is created which is 8 times the input size
    so we apply it with our _rowsise so we dont realize the full transform at once
    """
    shifts = torch.tensor([4 * i for i in nibble], dtype=torch.int32, device=x.device)
    return ((x[..., None] >> shifts) & 15).to(torch.uint8).flatten(-2)

def _nibbles(x, nibble=range(8)):
    return _rowwise(_nibbles_rows, x, nibble=nibble)

def pack_q4(q, half = 32):
    """
    We have to take the uint8 tensors of 4 bit values (0-15) of shape [NxK] and pack
    into the layout expected by Q4KWeight

        chunks of 2 * half weights
        stored in half bytes
        byte j of a chunk holds value j in the low nibble and value (half + j) in the high nibble

    this is the inverse of the repack_q4 from earlier
    """
    N, K = q.shape
    w = q.view(N, K // (2 * half), 2, half)
    return (w[..., 0, :] | (w[..., 1, :] << 4)).reshape(N, K // 2)

def _q4_weight(q, zeros, scales):
    """
    w = scale * (q - zero) -> our w = scale * q + offset with offset = -scale * zero
    """
    scales, zeros = scales.half().contiguous(), zeros.contiguous()     # the kernels step along K in them
    return Q4KWeight(pack_q4(q), scales, (-scales.float() * zeros.float()).half(), half=32)

def decode_awq(qweight, qzeros, scales):
    return _q4_weight(_nibbles(qweight, AWQ_NIBBLE).t().contiguous(),
                      _nibbles(qzeros, AWQ_NIBBLE).t(), scales.t())

def decode_gptq(qweight, qzeros, scales, g_idx):
    K = qweight.shape[0] * 8
    G = K // scales.shape[0]
    assert torch.equal(g_idx.long().cpu(), torch.arange(K) // G)
    return _q4_weight(_nibbles(qweight.t().contiguous()), (_nibbles(qzeros) + 1).t(), scales.t())

HF_QUANT_DECODERS = {"fp8": decode_fp8, "awq": decode_awq, "gptq": decode_gptq}

# MoE also needs quatnized experts in the fused_moe kernel. We already wrote fused_moe in 
# tinykernels, but that doesnt support any sort of dequantization. We add that here in a rewrite
# other parts of the moe (routing, alignment, activation functions...) stay the same

def _prune_moe_q_configs(configs, named_args, **kwargs):
    """
    8-bit: K steps of whole groups that divide K (no mask along K). 4-bit: BLOCK_K is bytes per
    step, which must stay inside one half of a chunk, so it divides H
    """
    arg = lambda k: kwargs.get(k, named_args.get(k))
    if arg("FOUR_BIT"):
        keep = [c for c in configs if arg("H") % c.kwargs["BLOCK_K"] == 0]
    else:
        keep = [c for c in configs if c.kwargs["BLOCK_K"] % arg("QGROUP") == 0 and arg("K") % c.kwargs["BLOCK_K"] == 0]
    return keep or configs[:1]

@triton.autotune(configs=[triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
                          for bn in (32, 64, 128) for bk in (32, 64, 128) for w in (4, 8) for s in (2, 3, 4)],
                 key=["N", "K", "BLOCK_M", "QGROUP", "HAS_OFFSET", "FOUR_BIT", "H"],
                 prune_configs_by={"early_config_prune": _prune_moe_q_configs})
@triton.jit
def _fused_moe_q_kernel(
    a_ptr,                  # [T, K] (GEMM 1: the tokens) or [T * TOP_K, K] (GEMM 2: one row per assignment)
    b_ptr,                  # 8-bit: [E, N, K] int8.  4-bit: [E, N, K / 2] uint8, two weights per byte
    s_ptr,                  # [E, N, K / QGROUP] fp16 scales
    o_ptr,                  # [E, N, K / QGROUP] fp16 offsets (HAS_OFFSET; always for 4-bit)
    c_ptr,                  # [T * TOP_K, N] output, one row per (token, slot) assignment
    topk_weights_ptr,       # [T * TOP_K] fp32 router weights
    sorted_token_ids_ptr,   # assignment indices grouped and padded by expert (moe_align_block_size)
    expert_ids_ptr,         # the expert of each BLOCK_M rows of sorted_token_ids (-1: another GPU's)
    num_post_padded_ptr,    # how many of sorted_token_ids are in use
    N, K,                   # output features, input features (weights per row)
    num_valid_tokens,       # T * TOP_K: padding rows of sorted_token_ids hold this value
    stride_am,              # a row to row (K is contiguous)
    stride_be, stride_bn,   # weights: expert to expert, row to row (bytes for 4-bit; K contiguous)
    stride_se, stride_sn,   # scales and offsets: expert to expert, row to row
    stride_cm,              # output row to row (N contiguous)
    BLOCK_M: tl.constexpr,  # assignment rows per tile (16 for decode, 64 otherwise)
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # 8-bit: weights per K step.  4-bit: BYTES per step (2 * BLOCK_K weights)
    GROUP_M: tl.constexpr,
    TOP_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    QGROUP: tl.constexpr,   # weights per scale
    HAS_OFFSET: tl.constexpr,
    FOUR_BIT: tl.constexpr,
    H: tl.constexpr,        # 4-bit only: half a chunk (a chunk is 2H weights in H bytes)
):
    """
    Same as our previous fused_moe, but with support for quantized weights. There are two options:

        8-bit: for every group (QGROUP) there is a scale to multiply by that we implement as:
               sum_k a * (s * q + o) = s * (a . q) + o * sum_k a
        4-bit: for every step of BLOCK_K bytes we unpack both nibbles, convert them to bf16 in register
               and do the same (q * scale + offset, as _linear_q4_kernel)
    """
    # which tile: the same GROUP_M swizzle as every matmul here
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_m = tl.num_programs(0) // num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    first_m = (pid // num_pid_in_group) * GROUP_M
    group_size = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % num_pid_in_group) % group_size
    pid_n = (pid % num_pid_in_group) // group_size

    # the grid is sized for the worst case routing: tiles past the rows in use have nothing to do
    if pid_m * BLOCK_M >= tl.load(num_post_padded_ptr):
        return

    # this tile's assignment rows (padding rows hold num_valid_tokens) and its one expert
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_m)                 
    token_mask = offs_token < num_valid_tokens
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)       
    n_ok = offs_n < N
    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_n[None, :]
    c_mask = token_mask[:, None] & n_ok[None, :]

    # another GPU's expert (expert parallel): write zeros, the all-reduce adds the real rows
    if expert < 0:
        tl.store(c_ptrs, tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty), mask=c_mask)
        return

    # row starts: activations (assignment // TOP_K is the token in GEMM 1; TOP_K = 1 in GEMM 2),
    # and this expert's weight / scale / offset rows
    a_rows = a_ptr + (offs_token // TOP_K).to(tl.int64)[:, None] * stride_am      
    b_rows = b_ptr + expert * stride_be + offs_n[:, None] * stride_bn          
    s_rows = s_ptr + expert * stride_se + offs_n[:, None] * stride_sn             
    o_rows = o_ptr + expert * stride_se + offs_n[:, None] * stride_sn            

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if FOUR_BIT:
        offs_b = tl.arange(0, BLOCK_K)
        for jb in range(0, K // 2, BLOCK_K):
            c = jb // H
            lo0 = c * 2 * H + (jb - c * H)                    
            b = tl.load(b_rows + (jb + offs_b)[None, :], mask=n_ok[:, None], other=0)                   
            a_lo = tl.load(a_rows + (lo0 + offs_b)[None, :], mask=token_mask[:, None], other=0.0)        
            a_hi = tl.load(a_rows + (lo0 + H + offs_b)[None, :], mask=token_mask[:, None], other=0.0)
            if QGROUP >= BLOCK_K:
                # one group covers each run: a scale and offset per row
                s_lo = tl.load(s_rows + lo0 // QGROUP, mask=n_ok[:, None], other=0.0).to(tl.float32)    
                s_hi = tl.load(s_rows + (lo0 + H) // QGROUP, mask=n_ok[:, None], other=0.0).to(tl.float32)
                o_lo = tl.load(o_rows + lo0 // QGROUP, mask=n_ok[:, None], other=0.0).to(tl.float32)
                o_hi = tl.load(o_rows + (lo0 + H) // QGROUP, mask=n_ok[:, None], other=0.0).to(tl.float32)
                lo = ((b & 15).to(tl.float32) * s_lo + o_lo).to(a_lo.dtype)
                hi = ((b >> 4).to(tl.float32) * s_hi + o_hi).to(a_hi.dtype)
            else:
                # NG groups across each run: [BN, BK] -> [BN, NG, QGROUP], each group its own scale
                NG: tl.constexpr = BLOCK_K // QGROUP
                g = tl.arange(0, NG)
                s_lo = tl.load(s_rows + (lo0 // QGROUP + g)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
                s_hi = tl.load(s_rows + ((lo0 + H) // QGROUP + g)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
                o_lo = tl.load(o_rows + (lo0 // QGROUP + g)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
                o_hi = tl.load(o_rows + ((lo0 + H) // QGROUP + g)[None, :], mask=n_ok[:, None], other=0.0).to(tl.float32)
                lo = tl.reshape(tl.reshape((b & 15).to(tl.float32), (BLOCK_N, NG, QGROUP)) * s_lo[:, :, None]
                                + o_lo[:, :, None], (BLOCK_N, BLOCK_K)).to(a_lo.dtype)
                hi = tl.reshape(tl.reshape((b >> 4).to(tl.float32), (BLOCK_N, NG, QGROUP)) * s_hi[:, :, None]
                                + o_hi[:, :, None], (BLOCK_N, BLOCK_K)).to(a_hi.dtype)
            acc += tl.dot(a_lo, tl.trans(lo))
            acc += tl.dot(a_hi, tl.trans(hi))
    else:
        offs_g = tl.arange(0, QGROUP)
        s_cols = s_ptr + expert * stride_se + offs_n * stride_sn 
        o_cols = o_ptr + expert * stride_se + offs_n * stride_sn
        for k in range(0, K // BLOCK_K):
            for j in tl.static_range(BLOCK_K // QGROUP):
                g = k * (BLOCK_K // QGROUP) + j
                kk = g * QGROUP + offs_g
                a = tl.load(a_rows + kk[None, :], mask=token_mask[:, None], other=0.0)               
                q = tl.load(b_rows + kk[None, :], mask=n_ok[:, None], other=0)                       
                s = tl.load(s_cols + g, mask=n_ok, other=0.0).to(tl.float32)                       
                acc += tl.dot(a, tl.trans(q.to(a.dtype))) * s[None, :]
                if HAS_OFFSET:
                    o = tl.load(o_cols + g, mask=n_ok, other=0.0).to(tl.float32)
                    acc += tl.sum(a.to(tl.float32), 1)[:, None] * o[None, :]

    # GEMM 2 scales each assignment row by its router weight here, before the top_k rows are summed
    if MUL_ROUTED_WEIGHT:
        w = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        acc = acc * w[:, None]

    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)

def _stack_parts(w):
    """Figure out the true shape based on the data type, as Q4 packs two weights into every byte"""
    if isinstance(w, Q4KWeight):
        return w.qs, w.scale, w.offset, True, w.half, w.qs.shape[-1] * 2
    return w.q, w.scale, w.offset, False, 1, w.q.shape[-1]

def _moe_gemm_q(a, w, c, topk_weights, sorted_ids, expert_ids, num_post_padded, top_k, mul_weight, block_m):
    """one grouped GEMM: c[assignment] = a[token] @ w[expert].T"""
    data, scale, offset, four, half, K = _stack_parts(w)
    N = data.shape[1]
    assert a.stride(-1) == 1 and c.stride(-1) == 1 and data.is_contiguous() and scale.is_contiguous()
    assert offset is None or offset.stride() == scale.stride()
    grid = lambda META: (triton.cdiv(sorted_ids.numel(), block_m) * triton.cdiv(N, META["BLOCK_N"]),)
    _fused_moe_q_kernel[grid](
        a, data, scale, offset if offset is not None else scale, c,
        topk_weights, sorted_ids, expert_ids, num_post_padded,
        N, K, topk_weights.numel(),
        a.stride(0), data.stride(0), data.stride(1), scale.stride(0), scale.stride(1), c.stride(0),
        BLOCK_M=block_m, GROUP_M=8, TOP_K=top_k, MUL_ROUTED_WEIGHT=mul_weight,
        QGROUP=K // scale.shape[-1], HAS_OFFSET=offset is not None, FOUR_BIT=four, H=half)

def _num_experts_and_rows(w):
    t = w if torch.is_tensor(w) else (w.qs if isinstance(w, Q4KWeight) else w.q)
    return t.shape[0], t.shape[1]

def fused_moe(x, w13, w2, topk_weights, topk_ids, sum_topk=True, num_experts=None):
    """
    Same fused_moe as written in tiny kernels, just using our quantized moe isntead
    """
    if torch.is_tensor(w13) and torch.is_tensor(w2):
        return tk.fused_moe(x, w13, w2, topk_weights, topk_ids, sum_topk=sum_topk, num_experts=num_experts)
    assert not torch.is_tensor(w13) and not torch.is_tensor(w2), "both GEMMs quantized, or neither"
    T, H = x.shape
    E, two_i = _num_experts_and_rows(w13)
    top_k = topk_ids.shape[1]

    # decode: few rows per expert, so a tall tile would be mostly padding (as tinykernels). Rows per
    # expert is T * top_k over all the model's experts: under expert parallelism this GPU holds only
    # E of them, and rows routed to the other GPUs' experts are skipped
    block_m = 16 if T * top_k <= 4 * (num_experts or E) else 64
    sorted_ids, expert_ids, num_post_padded = tk.moe_align_block_size_triton(topk_ids, block_m, E)
    topk_weights = topk_weights.to(torch.float32).flatten()

    # GEMM 1: every (token, slot) row through its expert's gate|up
    x = x if x.stride(-1) == 1 else x.contiguous()
    inter = torch.empty(T * top_k, two_i, dtype=x.dtype, device=x.device)
    _moe_gemm_q(x, w13, inter, topk_weights, sorted_ids, expert_ids, num_post_padded, top_k, False, block_m)

    act = tk.silu_and_mul(inter[:, :two_i // 2], inter[:, two_i // 2:])

    # GEMM 2: down projection, scaled by the router weight
    out = torch.empty(T * top_k, H, dtype=x.dtype, device=x.device)
    _moe_gemm_q(act, w2, out, topk_weights, sorted_ids, expert_ids, num_post_padded, 1, True, block_m)
    return out.view(T, top_k, H).sum(1) if sum_topk else out

@torch.inference_mode()
def autotune_fused_moe(w13, w2, top_k, max_num_tokens, dtype=torch.bfloat16, num_experts=None):
    """trigger autotuning"""
    E, _ = _num_experts_and_rows(w13)
    H = _num_experts_and_rows(w2)[1]
    dev = (w13 if torch.is_tensor(w13) else _stack_parts(w13)[1]).device
    for T in (1, max_num_tokens):
        x = torch.randn(T, H, device=dev, dtype=dtype)
        ids = torch.randint(0, E, (T, top_k), device=dev)
        fused_moe(x, w13, w2, torch.rand(T, top_k, device=dev), ids, num_experts=num_experts)

def _expert_format(w):
    """what decides whether two experts can share one stacked buffer"""
    if isinstance(w, Q4KWeight):
        return ("4-bit", w.shape[1] // w.scale.shape[-1], w.half)
    return ("8-bit", w.q.shape[-1] // w.scale.shape[-1], w.offset is not None)

class ExpertStack:
    """
    One GEMM's experts (w13 or w2) stacked [E, N, K], kept in the format they arrive in. The buffers
    are made when the first expert arrives, from its format:

        Q4KWeight (GPTQ / AWQ / Q4_K)           4-bit, repacked to half 128 when K allows (pack())
        Q8Weight (Q8_0 / Q6_K / Q5_K)           8-bit, as it is
        a float tensor, or an FP8 Q8Weight      quantized to Q8_0 (the kernel has no FP8 mode)

    """
    def __init__(self, E, N, K):
        self.E, self.N, self.K, self.w = E, N, K, None

    @staticmethod
    def _prepare(piece):
        # if its a normal tensor it is just bf16/fp16 in which case convert to int8 
        if torch.is_tensor(piece):
            return Q8Weight(*quantize_q8_0(piece))
        # if fp8 dequantize to float32 and requantize to int8 (no current support for fp8 in MoE)
        if isinstance(piece, Q8Weight) and piece.fp8:
            return Q8Weight(*quantize_q8_0(piece.dequantize(torch.float32)))
        # otherwise it is already Q4K or Q8, and we run their default .pack() method (nothing for q8, repack to 128 in q4k)
        return piece.pack()

    def put(self, e, start, piece):
        """
        inert expert e's weights [NxK] starting at output row start. The first call allocates the full 
        [E x N x ...] buffers from the pieces format, and later calls match that format
        """
        piece = self._prepare(piece)
        n, k = piece.shape
        assert k == self.K and start + n <= self.N, f"expert piece {tuple(piece.shape)} at row {start} of [{self.N}, {self.K}]"

        # lazy allocation of the first expert
        if self.w is None:
            G = k // piece.scale.shape[-1] # infer the group size
            dev = piece.scale.device 

            # zero filled stack of shape [E x N x last]
            stack = lambda last, dt: torch.zeros(self.E, self.N, last, dtype=dt, device=dev)
            
            if isinstance(piece, Q4KWeight):
                # q4: qs is packed 2*4bit, uint8 of length k//2
                self.w = Q4KWeight(
                    stack(k // 2, torch.uint8),    # qs
                    stack(k // G, torch.float16),  # scale
                    stack(k // G, torch.float16),   # offset / zero point
                    piece.half
                )
            else:
                # q8 (or q6/q5) share the same q8weight container
                self.w = Q8Weight(
                    stack(k, torch.int8),           # qs
                    stack(k // G, torch.float16),   # scale
                    stack(k // G, torch.float16) if piece.offset is not None else None
                )

        # all experts in this GEMM must have the same format
        assert _expert_format(self.w[0]) == _expert_format(piece), \
            f"expert {e}: format {_expert_format(piece)} doesn't match this GEMM's {_expert_format(self.w[0])}"
        
        # write the piece into its row slice of expert e
        rows = slice(start, start + n)
        if isinstance(piece, Q4KWeight):
            self.w.qs[e, rows], self.w.scale[e, rows], self.w.offset[e, rows] = piece.qs, piece.scale, piece.offset
        else:
            self.w.q[e, rows], self.w.scale[e, rows] = piece.q, piece.scale
            if piece.offset is not None:
                self.w.offset[e, rows] = piece.offset

if __name__ == "__main__":
    

    ### QUANT/DEQUANT EXAMPLE ###
    rand = torch.cat([
        torch.randn(4,2048) * 0.1,   # Small weights
        torch.randn(4,2048) * 100.0  # Large weights
    ], dim=-1).to(torch.bfloat16)

    q, d = quantize_q8_0(rand)
    dequant_rand = dequantize_q8_0(q, d)

    print("Group-wise MSE:", (rand.float() - dequant_rand.float()).square().mean().item())

    print(d.shape)

