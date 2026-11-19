from dataclasses import dataclass

@dataclass(frozen=True)
class KVCache:
    """A layer that keeps paged K/V: the engine allocates [2, num_blocks, block_size, num_kv_heads, head_dim]"""
    num_heads: int      # query heads (for tuning the attention kernels)
    num_kv_heads: int
    head_dim: int
    window: int | None = None   # sliding window: a query at p sees keys (p - window, p]. None = full

from models import llama, olmo

ARCHITECTURES = (llama, olmo)

def get_architecture(model_type: str):
    """the module that implements this config.json model_type"""
    for arch in ARCHITECTURES:
        if model_type in arch.MODEL_TYPES:
            return arch
    supported = [t for arch in ARCHITECTURES for t in arch.MODEL_TYPES]
    raise AssertionError(f"model_type {model_type!r} isn't supported, these are: {supported}")