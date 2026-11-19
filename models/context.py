"""
What the engine stes and every model layer later reads
"""
ATTN_FN = None           # the attention backend: ATTENTION_BACKENDS[cfg.attention_backend]
TRITON_KERNELS = True   # layers call the fused kernels in tinykernels.py instead of torch ops
ATTN_META = None         # AttnMetadata for this step, None during the memory profiling run
TP_RANK, TP_SIZE = 0, 1  # By default we use rank 0 with 1 worker.
TP_P2P = None            # tc.P2PAllReduce when cfg.p2p_all_reduce, else tp_all_reduce uses NCCL