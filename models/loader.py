"""
Weights into a Model: Hugging Face safetensors (plain, or pre-quantized FP8 / AWQ / GPTQ) or a
llama.cpp GGUF file. Generic over architectures: the model's module (models/<name>.py) says how
checkpoint names map onto its parameters (checkpoint_name, EXPERT_KEY, FUSED_KEY, FUSED_PARTS).
"""
import glob
import os
import warnings

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig

from models import get_architecture
from models import layers
from models.layers import load_shard, tq

PREQUANTIZED = ("fp8", "awq", "gptq") # the checkpoint formats load_model reads

def checkpoint_quant_method(model: str) -> str | None:
    """
    How a Hugging Face checkpoint's weights are stored, from its config.json: None for plain
    floats, otherwise quantization_config.quant_method ("fp8", "gptq", "awq", ...)
    """
    return (getattr(AutoConfig.from_pretrained(model), "quantization_config", None) or {}).get("quant_method")

def load_model(name, 
               dtype, 
               max_position, 
               tp_rank = 0, 
               tp_size = 1, 
               expert_parallel=False,
               quantize=None,
               gguf=None
):
    """
    Helper method to load weights into the model (this ranks shard of them). With gguf the
    weights come from that llama.cpp file, and name only supplies config.json and the tokenizer
    """

    path = name if os.path.isdir(name) else snapshot_download(
        name, allow_patterns=["*.json", "tokenizer*", "*.txt"] + ([] if gguf else ["*.safetensors"])
    )

    cfg = AutoConfig.from_pretrained(path)
    arch = get_architecture(cfg.model_type)     # models/<name>.py for this model_type

    # how this architecture splits its checkpoint tensors under tensor parallel (by name)
    split = dict(column=getattr(arch, "COLUMN_PARALLEL", layers.COLUMN_PARALLEL),
                 row=getattr(arch, "ROW_PARALLEL", layers.ROW_PARALLEL))

    if tp_size > 1:
        shard = getattr(arch, "shard_config", layers.shard_config)
        cfg = shard(cfg, tp_size, tp_rank, expert_parallel)
        
    cfg.quant = quantize          # read by SparseMoE and make_linear

    qcfg = getattr(cfg, "quantization_config", None) or {}
    method = qcfg.get("quant_method")
    assert method in (None, *PREQUANTIZED), f"{method} checkpoints aren't supported (these are: {PREQUANTIZED})"
    if method:
        assert quantize, f"a {method} checkpoint loads into the quantized layers (Config sets quantize for it)"
    if method == "fp8":
        assert qcfg.get("fmt", "e4m3") == "e4m3" and qcfg.get("weight_block_size") == [tq.FP8_BLOCK] * 2, \
            f"only e4m3 FP8 in blocks of {tq.FP8_BLOCK} x {tq.FP8_BLOCK} is supported, this one is {qcfg}"
    elif method in ("awq", "gptq"):
        assert qcfg.get("bits") == 4, f"only 4-bit {method} is supported, this one is {qcfg}"
        assert method != "awq" or qcfg.get("version", "gemm") == "gemm", f"only AWQ's gemm packing is supported: {qcfg}"
        assert method != "gptq" or qcfg.get("checkpoint_format", "gptq") == "gptq", f"only GPTQ's v1 format is supported: {qcfg}"
    parts_of = tq.HF_QUANT_PARTS.get(method, ())

    # load model in our wanted dtype
    torch.set_default_dtype(dtype)
    with torch.device("cuda"):
        model = arch.Model(cfg, max_position)

    # set back to the standard float32
    torch.set_default_dtype(torch.float32)
    params = dict(model.named_parameters())
    loaded, unused = set(), []

    # tq needs Triton, so only touch it when quantizing (isinstance against () is always False)
    qlinear = tq.QLinear if quantize else ()
    qweights = (tq.Q8Weight, tq.Q4KWeight) if quantize else ()

    def assign(path, attr, src, rows=None):
        # path: lm_head
        # attr: weight
        # src: tensor to copy in (or a tq.Q8Weight / Q4KWeight)
        # rows: what row indexed to copy into

        # search for a key like "lm_head"
        module = model.get_submodule(path)
        quantized = isinstance(src, qweights)

        # a QLinear keeps quantized weights as they are, and quantizes bf16 to Q8_0 on the way in
        if isinstance(module, qlinear) and attr == "weight":
            w = src if quantized else tq.Q8Weight(*tq.quantize_q8_0(src))
            start = rows.start if rows is not None else 0
            module.set_rows(start, start + w.shape[0], w)
            return

        # what are the assigned rows
        r = rows if rows is not None else slice(None)

        # basically lm_head.weight[rows] = src inplace (a quantized weight into a plain layer, like
        # the embedding table of a GGUF, is dequantized on the way in)
        # (straight into the layer's dtype: bf16, or fp16 on a GPU without bf16)
        target = getattr(module, attr)
        target[r].copy_(src.dequantize(target.dtype) if quantized else src)

        # remember it was filled, so we can check nothing was missed at the end
        loaded.add(f"{path}.{attr}")

    def has_target(name_):
        # does the model have this tensor? A QLinear's weight isn't an nn.Parameter
        path, _, attr = name_.rpartition(".")
        try:
            module = model.get_submodule(path)
        except AttributeError:
            return False
        return getattr(module, attr, None) is not None or (isinstance(module, qlinear) and attr == "weight")

    def load_tensor(fh, key):
        # one checkpoint tensor (this GPU's slice of it) into the model
        name_ = arch.checkpoint_name(key)

        ### MoE: separate tensors per expert go into the layer's stacked w13 / w2 ###
        if arch.EXPERT_KEY is not None and (m := arch.EXPERT_KEY.fullmatch(name_)):
            moe = model.get_submodule(m["moe"])
            if moe.load_expert(int(m["expert"]), m["proj"], fh, key, tp_rank, tp_size):
                loaded.add(f"{m['moe']}.{'w2' if m['proj'] == 'down_proj' else 'w13'}")

        ### q/k/v and gate/up: each goes into its row range of the fused projection.
        ### load_shard still sees the original name, so under tensor parallelism it
        ### returns THIS GPU's slice of q (or k, ...), and each GPU's fused weight
        ### ends up [its q heads; its k heads; its v heads], never a cut of the stack
        elif m := arch.FUSED_KEY.fullmatch(name_):
            module = model.get_submodule(m[1])
            fused, part = arch.FUSED_PARTS[m[2]]
            sizes = getattr(module, fused.removesuffix("_proj") + "_sizes")   # qkv_sizes, gate_up_sizes
            start = sum(sizes[:part])
            assign(f"{m[1]}.{fused}", m[3], load_shard(fh, key, tp_rank, tp_size, **split),
                   rows=slice(start, start + sizes[part]))

        ### lm_head and the embedding table under tensor parallel: this GPU's rows of the ###
        ### vocabulary. The last GPU's slice can be short; its spare rows stay zero, and ###
        ### Model.logits drops their scores ###
        elif tp_size > 1 and (name_ == "embed_tokens.weight" or (name_ == "lm_head.weight" and not model.tie)):
            module = name_.removesuffix(".weight")
            sl = fh.get_slice(key)
            n = model.embed_tokens.num_embeddings       # lm_head has the same number of rows
            lo, hi = tp_rank * n, min((tp_rank + 1) * n, sl.get_shape()[0])

            # a quantized lm_head has no weight to zero: QLinear leaves rows it wasn't given at zero
            for p in model.get_submodule(module).parameters():
                p.zero_()
            assign(module, "weight", sl[lo:hi], rows=slice(0, hi - lo))

        # everything else: a parameter with the same name (norms, embedding, o_proj, ...)
        elif has_target(name_):
            path, _, attr = name_.rpartition(".")
            assign(path, attr, load_shard(fh, key, tp_rank, tp_size, **split))

        # the checkpoint has it, we don't (e.g. lm_head.weight on a tied model)
        else:
            unused.append(key)

    pending = {}        # quantized layers waiting for the rest of their parts: {layer: {part: tensor}}

    def is_part(fh, key):
        # one of a quantized layer's tensors? FP8's weight has a plain name, so that one goes by dtype
        part = key.rpartition(".")[2]
        return part in parts_of and (part != "weight" or fh.get_slice(key).get_dtype() == "F8_E4M3")

    def load_part(fh, key):
        """
        A quantized layer's parts (X.qweight, X.scales, ...) are separate checkpoint tensors, not always
        in the same file. Hold them until the last one arrives, then decode them into one weight and
        load that as the X.weight it stands for
        """
        layer, _, part = key.rpartition(".")
        parts = pending.setdefault(layer, {})
        parts[part] = fh.get_tensor(key)
        if len(parts) < len(parts_of):
            return
        del pending[layer]
        w = tq.HF_QUANT_DECODERS[method](*(parts[p] for p in parts_of))
        name = layer + ".weight"

        # experts too: SparseMoE keeps them in their own format (GPTQ / AWQ at 4 bits; FP8 as Q8_0)
        load_tensor(tq.TensorFile({name: w}), name)

    with torch.no_grad():
        if gguf:
            ### GGUF: dense tensors through the same path as safetensors; experts in their own format ###
            for key, kind, tensors in tq.read_gguf(gguf):
                if kind == "dense":
                    load_tensor(tq.TensorFile({key: tensors}), key)
                    continue
                layer, proj = int(key.split(".")[2]), key.rsplit(".", 1)[1]
                moe = model.get_submodule(f"layers.{layer}.mlp")
                # tensors: all of this layer's experts stacked [E, N, K], indexed expert by expert
                for e in range(tensors.shape[0]):
                    moe.load_expert_weight(e, proj, tensors[e], tp_rank, tp_size)
                loaded.add(f"layers.{layer}.mlp.{'w2' if proj == 'down_proj' else 'w13'}")
        else:
            for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
                with safe_open(f, "pt", device=f"cuda:{torch.cuda.current_device()}") as fh:
                    for key in fh.keys():
                        (load_part if is_part(fh, key) else load_tensor)(fh, key)
            assert not pending, f"quantized layers missing some of their {parts_of}: {list(pending)[:3]}"

    ### quantized layers hold their weights outside nn.Parameters: check those got every row ###
    ### (the last GPU's vocabulary slice may be short, its padding rows are never filled) ###
    for path, mod in model.named_modules():
        if isinstance(mod, qlinear):
            mod.merge_segments()
        if isinstance(mod, qlinear) and not (path == "lm_head" and mod.segments):
            assert mod.rows_filled() == mod.out_features, \
                f"{path}: the checkpoint filled {mod.rows_filled()} of {mod.out_features} rows"

    ### a weight the checkpoint never filled would silently stay random, so fail loudly ###
    ### (usually a new architecture whose names don't match ours) ###
    missing = sorted(set(params) - loaded)
    assert not missing, f"{len(missing)} parameters not found in the checkpoint, e.g. {missing[:3]}"

    ### the other direction: checkpoint tensors we have no place for. Harmless for a ###
    ### tied lm_head, but e.g. Qwen1.5-MoE's shared_expert would be silently dropped ###
    if unused and tp_rank == 0:
        warnings.warn(f"ignored {len(unused)} checkpoint tensors, e.g. {unused[:3]}")
    return model.eval()
