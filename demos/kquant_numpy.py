"""
How GGUFs store weights and how we can unpack in numpy
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=110)
rng = np.random.default_rng(0)

def check_with_gguf(block, kind, w2):
    """Decode our bytes with llama.cpp's own decoder (the gguf package) and compare to ours."""
    try:
        from gguf import GGMLQuantizationType, quants
        ref = quants.dequantize(block[None], getattr(GGMLQuantizationType, kind))[0]
        print(f"  gguf's decoder agrees: {np.allclose(ref, w2, atol=1e-6)} (max difference {np.abs(ref - w2).max():.1e})")
    except ImportError:
        print("  (pip install gguf to check against llama.cpp's own decoder)")

def q8_0():

    """
    q8_0 is the simplest format. Blocks of 32 weights, one fp16 scale each, and q is a whole signed byte

        typedef struct {
            ggml_half d;              //  2 bytes  fp16 scale
            int8_t    qs[32];         // 32 bytes  one signed 8-bit value per weight
        } block_q8_0;                 // 34 bytes for 32 weights = 8.5 bits per weight

        w = d * q        q in -127..127

    "_0" = symmetric: no min, q is centred on zero by being signed. Only one level of scale, and
    8 bits is exactly a byte, so there is no bit packing at all.
    """
    w = (rng.standard_normal(256) * 0.05).astype(np.float32)
    blocks = w.reshape(8, 32)

    # one scale per block. The largets |w| maps q to 127, we use -127 to 127 instead of -128 to 127
    # so the range is the same on both sides of 0 for simplicity
    amax = np.abs(blocks).max(axis=1)              # [8]
    d = (amax / 127).astype(np.float16)            # [8], stored as fp16

    # divide and round, ensure we dont divide by zero
    safe = np.where(d > 0, d.astype(np.float32), 1)                              # dont divide by 0
    q = np.clip(np.round(blocks / safe[:, None]), -127, 127).astype(np.int8)    # [8, 32]    

    # pack block after block, each 2 bytes of d is followed by its 32 bytes of q, so 34 bytes per block
    block = np.concatenate([d.view(np.uint8).reshape(8, 2), q.view(np.uint8)], axis=1).reshape(-1) # 8 blocks of 34

    # unpack it
    raw = block.reshape(8, 34)
    d2 = raw[:, 0:2].copy().view(np.float16)[:, 0].astype(np.float32)   # [8]
    q2 = raw[:, 2:34].view(np.int8).astype(np.float32)                  # [8, 32], signed again
    w2 = (d2[:, None] * q2).reshape(256)          

    check_with_gguf(block, "Q8_0", w2)

def q4_k():

    """
    Q4_K will be the first of the K Quants we are implementing (Q4_K, Q5_K, Q6_K)


    K whats are different as they have two levels of scale. In our previous Q8_0, every 
    32 weights has its own fp16 scale. Taht is 16 extra bits PER 32 weights. This is ifne at 8 bits
    per weight, but as the number of bits to represent the weights go down, it takes up proportionally
    larger and larger pieces. 

    K Quants work on super-blocks of 256 weights, split into groups (8 groups of 32 here)

        level 1: each group gets a scale and a min but stored as small 6 bit integers, not fp16
        level 2: those integers are fractions of ONE fp16 d (and one fp16 dmin) shared by all 256. the groups
                 real scale is d * sc[g], its real min is dmin * m[g].

    This way each group pays 6 + 6 bits instead of 16 + 16, adn two fp16s are split over 256 weights. The cost
    is the scales themselves are slightly rounded. Q4_K uses a min (asymmetric), q runs from 0 to 16 from the groups
    min to the max, so no level is wasted on values the group doesnt have

     typedef struct {
            ggml_half d;              //   2 bytes  fp16: scales the sub-scales
            ggml_half dmin;           //   2 bytes  fp16: scales the sub-mins
            uint8_t   scales[12];     //  12 bytes  eight 6-bit sc + eight 6-bit m
            uint8_t   qs[128];        // 128 bytes  two 4-bit weights per byte
        } block_q4_K;                 // 144 bytes for 256 weights = 4.5 bits per weight

        w = d * sc[g] * q - dmin * m[g]        g = i // 32 (8 groups),  q in 0..15

    """
    w = (rng.standard_normal(256) * 0.05).astype(np.float32)
    w[64:96] += 0.03
    groups = w.reshape(8, 32)

    # level 1: a scale and min per group
    # each group has a scale and a min. 4 bits is 2**4 = 16 so q=0 is the groups min and q=15 
    # is the groups max. 
    # lo is the bottom of each group's range, the value of 0 decodes to:
    #   groups.min(axis=1)    [8] each group's smallest weight
    #   np.minimum(..., 0)    compare each with 0 element by element, keep the smaller:
    #                         a negative min (e.g. -0.116) stays as it is, a positive one becomes 0
    # we clip because later as q=0 decodes to d*sc*0 - dmin*m = -dmin*m, and m is unsigned (0..63) and dmin >= 0
    # so the bottom of a group's range can only be 0 or below, never above. for a group that is all positive
    # (lets say if we had 0.02 ... 0.11) the range cant start at 0.02, so we start at 0 instead (losing some dynamic
    # range in what we can represent). Practically in llms, weights are typically centered at zero so this is ok
    lo = np.minimum(groups.min(axis=1), 0) # we subtract min >= 0 so we clip at 0
    hi = groups.max(axis=1)
    scale_g = (hi - lo) / 15 # 15 as the range for 4 bits is 0-15
    min_g = -lo # real min per group, stored positive and subtracted

    # now we quantize the scale_g and min_g as well as a 6 bit integer (0...63)
    d = np.float16(scale_g.max() / 63)
    dmin = np.float16(min_g.max() / 63)
    sc = np.clip(np.round(scale_g / np.float32(d)), 0, 63).astype(np.uint8)
    m = np.clip(np.round(min_g / np.float32(dmin)), 0, 63).astype(np.uint8) if dmin > 0 else np.zeros(8, np.uint8)

    # what these quantized values actually represent
    eff_scale = np.float32(d) * sc
    eff_min = np.float32(dmin) * m

    # rescale the weights accordingly. If w = scale[g] * q - min[g] (scale = d*sc, min = dmin*m)
    # then q = (w + min[g]) / scale[g]
    safe = np.where(eff_scale > 0, eff_scale, 1) # dont divide by 0
    q = np.clip(
        np.round(
            (groups + eff_min[:, None]) / safe[:, None]
        ), 0, 15
    ).astype(np.uint8)
    q = q.reshape(256)

    # pack into 144 bytes
    # 12 bytes for 16 six-bit numbers (96 bits), remember each byte is 8 bits. This layout allows us
    # to store 16 6 bit numbers in the space of 12 bytes as 16 * 6 = 12 * 8 = 96. There are 8 groups
    # from 0...7, each group has to store both the sc and m so the setup is simple
    # first, bytes 0-3 hold all of sc[0...3]; this only uses 6 of the bits so each byte has 2 leftover
    # second, bytes 4-7 hold all of m[0...3]; this only uses the first 6 bits so each byte has 2 leftover
    # third, we have 8 groups in total. We have only stored 4 groups of sc and m. So for groups 4...7,
    # the bottom 4 bits of sc are packed with the bottom 4 bits of m together in bytes 8...11. That leaves
    # the top 2 bits of each of sc[4...7] and m[4...7], which go into the 2 leftover bits at the top of
    # bytes 0-3 (for sc) and bytes 4-7 (for m)
    scales = np.zeros(12, np.uint8)
    # bytes 0-3:  sc[0..3] whole in bits 0-5 (each is < 64, so it already fits in 6 bits).
    #             sc[4..7] >> 4 keeps their top 2 bits; << 6 moves them up into bits 6-7.
    #             | puts the two together, since they don't overlap.
    scales[0:4] = sc[:4] | ((sc[4:] >> 4) << 6)

    # bytes 4-7:  the same for the mins: m[0..3] whole in bits 0-5, top 2 bits of m[4..7] in bits 6-7.
    scales[4:8] = m[:4] | ((m[4:] >> 4) << 6)

    # bytes 8-11: the leftover bottom 4 bits of groups 4-7.
    #             sc[4..7] & 15 keeps their bottom 4 bits -> low nibble (bits 0-3).
    #             m[4..7] & 15 keeps their bottom 4 bits, << 4 moves them to the high nibble (bits 4-7).
    scales[8:12] = (sc[4:] & 15) | ((m[4:] & 15) << 4)

    # now for the actual weights that are 4 bits, we have 256 of them, and its given as 4 chunks of 64 weights.
    # 4 bits is exactly half a byte, so every byte holds two whole weights: 256 x 4 bits = 128 bytes.
    # Nothing is left over, so unlike Q5_K there is no qh.
    qs = np.zeros(128, np.uint8) # where we store our 4 bits packed together
    for c in range(4):
        a = q[64*c: 64*c+32] # first half of the chunk (group 2c)
        b = q[64*c+32: 64*c+64] # second half of chunk (group 2c + 1)

        # each byte holds 2 weights, one from a one from b. a takes bits 0-3, and we move b up
        # (<< 4) so it takes bits 4-7. q is already 0..15, so no & 15 is needed to drop a 5th bit
        qs[32 * c: 32 * c + 32] = a | (b << 4)

    # Then we pack it all together
    block = np.concatenate([np.array([d]).view(np.uint8), np.array([dmin]).view(np.uint8), scales, qs])

    # Now to unpack it and go backwards!
    # the two fp16 numbers, bytes 0-1, 2-3. block[0:2] is two raw bytes, .view(np.float16) reinterprets them
    # as one fp16, .astype(np.float32) then actually casts to float32
    d2 = block[0:2].view(np.float16)[0].astype(np.float32)
    dmin2 = block[2:4].view(np.float16)[0].astype(np.float32)

    # then we have our 12 length scales
    # Reverse of the packing above. As a reminder, the layout of s[0..11] is:
    #   s[0..3]   bits 0-5 = sc[0..3]          bits 6-7 = top 2 bits of sc[4..7]
    #   s[4..7]   bits 0-5 = m[0..3]           bits 6-7 = top 2 bits of m[4..7]
    #   s[8..11]  bits 0-3 = bottom 4 of sc[4..7]   bits 4-7 = bottom 4 of m[4..7]
    # Cast to int32 first so no shift below can overflow a uint8 (the values all fit, this is just safe).
    s = block[4:16].astype(np.int32)

    # sc for groups 0-3:  s[0:4] & 63          keep bits 0-5, drop the 2 borrowed bits on top
    # sc for groups 4-7:  s[8:12] & 15         bottom 4 bits, from the low nibble of bytes 8-11
    #                     s[0:4] >> 6          top 2 bits, from bits 6-7 of bytes 0-3 ...
    #                     ... << 4             ... moved up to bits 4-5, above the bottom 4
    #                     |                    join them: a full 6-bit value
    # concatenate gives sc2 = [sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7]
    sc2 = np.concatenate([s[0:4] & 63, (s[8:12] & 15) | ((s[0:4] >> 6) << 4)])
    m2 = np.concatenate([s[4:8] & 63, (s[8:12] >> 4) | ((s[4:8] >> 6) << 4)])

    # lastly we unpack our actual weights
    qs2 = block[16:144].astype(np.int32).reshape(4, 32) # 128 values, 4x32 as its really 4x64, but each element has 2 weights packed
    q2 = np.zeros(256, np.int32)
    for c in range(4):
        #   qs2[c] & 15             low nibble of each byte  = a's weight (first half of the chunk)
        #   qs2[c] >> 4             high nibble of each byte = b's weight (second half), shifted down
        # no 5th bit to add back, the nibble is the whole q
        q2[64 * c: 64 * c + 32] = qs2[c] & 15
        q2[64 * c + 32: 64 * c + 64] = qs2[c] >> 4

    # of course these weights we have here need to be dequantized, for which we have the rule
    # w = d * sc[g] * q - dmin * m[g]
    group_scale = d2 * sc2
    group_offset = -dmin2 * m2 # multiply by negative to just put it back how it should be
    w2 = group_scale.repeat(32) * q2 + group_offset.repeat(32)

    check_with_gguf(block, "Q4_K", w2)

def q5_k():
    # the weights are 256 consecutive weights in a row, 8 groups of 32
    w = (rng.standard_normal(256) * 0.05).astype(np.float32)
    w[64:96] += 0.03 # give a little offset to a group
    groups = w.reshape(8, 32)

    # First, each group has a scale and a min. 5 bits is 2**5 = 32 levels, so 
    # q=0 is the groups min and q=31 is the max. 
    lo = np.minimum(groups.min(axis=1), 0) # we subtract min >= 0 so we clip at 0
    hi = groups.max(axis=1)
    scale_g = (hi - lo) / 31 # scale per group
    min_g = -lo # real min per group, stored positive and subtracted

    # now we quantize the scale_g and min_g as well as a 6 bit integer (0...63)
    d = np.float16(scale_g.max() / 63)
    dmin = np.float16(min_g.max() / 63)
    sc = np.clip(np.round(scale_g / np.float32(d)), 0, 63).astype(np.uint8)
    m = np.clip(np.round(min_g / np.float32(dmin)), 0, 63).astype(np.uint8) if dmin > 0 else np.zeros(8, np.uint8)

    # what these quantized values actually represent
    eff_scale = np.float32(d) * sc
    eff_min = np.float32(dmin) * m

    # rescale the weights accordingly. If w = scale[g] * q - min[g] (scale = d*sc, min=dim*m)
    # then q = (w + min[g]) / scale[g]
    safe = np.where(eff_scale > 0, eff_scale, 1) # dont divide by 0
    q = np.clip(
        np.round(
            (groups + eff_min[:, None]) / safe[:, None]
        ), 0, 31
    ).astype(np.uint8)
    q = q.reshape(256)

    # pack into 176 bytes
    # 12 bytes for 16 six-bit numbers (96 bits), remember each byte is 8 bits. This layout allows us
    # to store 16 6 bit numbers in the space of 12 bytes as 16 * 6 = 12 * 8 = 96. There are 8 groups
    # from 0...7, each group has to store both the sc and m so the setup is simple
    # first, bytes 0-3 (24 bits total) holds all of sc[0...3], thish only uses 6 of the bits so each byte has 2 leftover
    # second bytes 3-7 holds all of m[0...3], this only uses the first 6 bits so each byte has 2 leftover
    # third, we have 8 groups in total. We have only stored 4 groups of sc and m. So we will pack for groups 4...7
    # the bottom 4 bits of sc packed with the bottom 4 bits of m together in bytes 8...11. This leaves 2 bits from the
    # groups 4-7, so we will pack groups 4-7 remaining 4 bits into the top of sc[4...7] and simialrly remaining 4
    # bits of m in the top of m[4...7]
    scales = np.zeros(12, np.uint8)
    # bytes 0-3:  sc[0..3] whole in bits 0-5 (each is < 64, so it already fits in 6 bits).
    #             sc[4..7] >> 4 keeps their top 2 bits; << 6 moves them up into bits 6-7.
    #             | puts the two together, since they don't overlap.
    scales[0:4] = sc[:4] | ((sc[4:] >> 4) << 6)

    # bytes 4-7:  the same for the mins: m[0..3] whole in bits 0-5, top 2 bits of m[4..7] in bits 6-7.
    scales[4:8] = m[:4] | ((m[4:] >> 4) << 6)

    # bytes 8-11: the leftover bottom 4 bits of groups 4-7.
    #             sc[4..7] & 15 keeps their bottom 4 bits -> low nibble (bits 0-3).
    #             m[4..7] & 15 keeps their bottom 4 bits, << 4 moves them to the high nibble (bits 4-7).
    scales[8:12] = (sc[4:] & 15) | ((m[4:] & 15) << 4)


    # now for the actual weights that are 5bits, we have 256 of them, and its given as 4 chunks of 64 weights.
    # the challenge is every byte holds 8 bits, which isnt a nice multiple of 5 so....
    # we set it so 8 bits whill hold 4 bits of one weight and 4 bits of another filling the 8 bits. Each has 
    # 1 bit remaining that we need to account for, this will be stored separately. 256 5 bits is 160 bytes
    # so we have 128 + 32 = 160
    qs = np.zeros(128, np.uint8) # where we store our 4 bits packed together
    qh = np.zeros(32, np.uint8) # where we store the leftovers
    for c in range(4):
        a = q[64*c: 64*c+32] # first half of the chunk
        b = q[64*c+32: 64*c+64] # second half of chunk

        # each byte holds 2 weights, one from a one from b (the first 4 bits of each of them)
        # and then they are packed together x&15 only keeps the first 4 bits, and then we move
        # b up so b takes bits 4-7, a takes bits 0-3
        qs[32 * c: 32 * c + 32] = (a & 15) | ((b & 15) << 4)

        # we have 1 leftover bit from each a and b, we will store them here. 
        # chunk 0 -> bits 0,1  chunk 1 -> bits 2, 3 chunk 2 -> bits 4, 5, ... chunk 3 -> bits 6,7
        #   a >> 4, b>>4 keeps only keeps the 5th bit
        #   << (2 * c) moved to this chunks first bit (bit 0, 2, 4, or 6)
        #   << (2 * c + 1) same but to the odd positions (bit 1, 3, 5, 7)
        #   qh |= it is or'd in, keeping the bits earlier chunks set just adding onto it
        qh |= ((a >> 4) << (2 * c)) | ((b >> 4) << (2 * c + 1))

    # Then we pack it all together
    block = np.concatenate([np.array([d]).view(np.uint8), np.array([dmin]).view(np.uint8), scales, qh, qs])

    # Now to unpack it and go backwards!
    # the two fp16 numbers, bytes 0-1, 2-3. block[0:2] is two raw bytes, .view(np.float16) reinterprets them
    # as one fp16, .astype(np.float32) then actually casts to float32
    d2 = block[0:2].view(np.float16)[0].astype(np.float32)
    dmin2 = block[2:4].view(np.float16)[0].astype(np.float32)

    # then we have our 12 length scales
    # Reverse of the packing above. As a reminder, the layout of s[0..11] is:
    #   s[0..3]   bits 0-5 = sc[0..3]          bits 6-7 = top 2 bits of sc[4..7]
    #   s[4..7]   bits 0-5 = m[0..3]           bits 6-7 = top 2 bits of m[4..7]
    #   s[8..11]  bits 0-3 = bottom 4 of sc[4..7]   bits 4-7 = bottom 4 of m[4..7]
    # Cast to int32 first so no shift below can overflow a uint8 (the values all fit, this is just safe).
    s = block[4:16].astype(np.int32)

    # sc for groups 0-3:  s[0:4] & 63          keep bits 0-5, drop the 2 borrowed bits on top
    # sc for groups 4-7:  s[8:12] & 15         bottom 4 bits, from the low nibble of bytes 8-11
    #                     s[0:4] >> 6          top 2 bits, from bits 6-7 of bytes 0-3 ...
    #                     ... << 4             ... moved up to bits 4-5, above the bottom 4
    #                     |                    join them: a full 6-bit value
    # concatenate gives sc2 = [sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7]
    sc2 = np.concatenate([s[0:4] & 63, (s[8:12] & 15) | ((s[0:4] >> 6) << 4)])
    m2 = np.concatenate([s[4:8] & 63, (s[8:12] >> 4) | ((s[4:8] >> 6) << 4)])

    # lastly we unpack our actual weights
    qh2 = block[16:48].astype(np.int32) # 32 values 
    qs2 = block[48:176].astype(np.int32).reshape(4, 32) # 128 values, 4x32 as its really 4x64, but each element has 2 bits packed
    q2 = np.zeros(256, np.int32)
    for c in range(4):
        #   qs2[c] & 15             low nibble of each byte = the low 4 bits of the weight
        #   qh2 >> (2 * c)          slide bit 2c of each qh byte (this chunk's first bit) down to bit 0
        #   & 1                     keep only that bit: the 5th bit, as 0 or 1
        #   << 4                    put it back at bit 4, i.e. worth 16
        #   +                       low 4 bits + 16 * 5th bit = the original 0..31
        q2[64 * c: 64 * c + 32] = (qs2[c] & 15) + (((qh2 >> (2 * c)) & 1) << 4)
        q2[64 * c + 32: 64 * c + 64] = (qs2[c] >> 4) + (((qh2 >> (2 * c + 1)) & 1) << 4)

    # of course these weights we have here need to be dequantized, for which we have the fule
    # w = d * sc[g] * q - dmin * m[g]
    group_scale = d2 * sc2
    group_offset = -dmin2 * m2 # multiply by negative to just put it back how it should be
    w2 = group_scale.repeat(32) * q2 + group_offset.repeat(32)

    # the bytes are a real Q5_K block: llama.cpp's own decoder (via the gguf package) agrees
    check_with_gguf(block, "Q5_K", w2)

def q6_k():
    """
    Q6_K 6 bit values with two levels of scale like the other K-Quants, but symmetric like
    Q8_0 (no dmin, no m). It also uses smaller groups of 16 sub-blocks of 16 weights instead of 8 
    groups of 32

        typedef struct {
            uint8_t   ql[128];        // 128 bytes  low 4 bits of every weight
            uint8_t   qh[64];         //  64 bytes  top 2 bits of every weight
            int8_t    scales[16];     //  16 bytes  one signed 8-bit sub-scale per 16 weights
            ggml_half d;              //   2 bytes  fp16: scales the sub-scales
        } block_q6_K;                 // 210 bytes for 256 weights = 6.5625 bits per weight

        w = d * sc[j] * (q - 32)        j = i // 16 (16 sub-blocks),  q in 0..63

    """

    w = (rng.standard_normal(256) * 0.05).astype(np.float32)
    sub = w.reshape(16, 16)                      # 16 sub-blocks of 16

    # level 1: each sub-block's own scale. q - 32 can reach -32 and +31; we use 31 for both sides
    # so the range is symmetric (the largest |w| becomes +-31)
    scale_j = np.abs(sub).max(axis=1) / 31       # [16]

    # level 2: one fp16 d and each sub-scale as an int8 multiple of it. The largest becomes 127. 
    d  = np.float16(scale_j.max() / 127)
    sc = np.clip(np.round(scale_j / np.float32(d)), -128, 127).astype(np.int8)
    eff_scale = np.float32(d) * sc # what the file can actually represent

    # q - 32 = w / scale[j], clipped to -32..31; then + 32 so it's stored as an unsigned 0..63
    safe = np.where(eff_scale != 0, eff_scale, 1)
    q = (np.clip(np.round(sub / safe[:, None]), -32, 31) + 32).astype(np.uint8).reshape(256)

    # pack. 6 bits = 4 low bits (into ql, two per byte) + 2 high bits (into qh, four per byte).
    # The block is walked in 2 halves of 128 weights, each half is 4 runs of 32 (r0..r3):
    #   ql: 64 bytes per half. Bytes 0-31 hold r0 (low nibble) and r2 (high nibble),
    #                          bytes 32-63 hold r1 (low nibble) and r3 (high nibble)
    #   qh: 32 bytes per half. Byte l holds the top 2 bits of all four runs' weight l:
    #       r0 -> bits 0-1, r1 -> bits 2-3, r2 -> bits 4-5, r3 -> bits 6-7
    ql = np.zeros(128, np.uint8)
    qh = np.zeros(64, np.uint8)
    for h in range(2):
        r0, r1, r2, r3 = q[128 * h: 128 * h + 128].reshape(4, 32)     # the four runs of this half
        #   & 15   keeps the low 4 bits;  << 4 moves r2 / r3 into the high nibble;  | joins them
        ql[64 * h: 64 * h + 32] = (r0 & 15) | ((r2 & 15) << 4)
        ql[64 * h + 32: 64 * h + 64] = (r1 & 15) | ((r3 & 15) << 4)
        #   >> 4   keeps the top 2 bits (bits 4-5 of a 6-bit value) as 0..3
        #   << 0, 2, 4, 6   moves each run's pair to its own 2 bits of the byte;  | stacks the four
        qh[32 * h: 32 * h + 32] = (r0 >> 4) | ((r1 >> 4) << 2) | ((r2 >> 4) << 4) | ((r3 >> 4) << 6)

    # pack it all together
    block = np.concatenate([ql, qh, sc.view(np.uint8), np.array([d]).view(np.uint8)])

    # unpack 
    ql2 = block[0:128].astype(np.int32)
    qh2 = block[128:192].astype(np.int32)
    sc2 = block[192:208].view(np.int8).astype(np.float32)        # view as int8: these bytes are signed
    d2 = block[208:210].view(np.float16)[0].astype(np.float32)   # d is the last 2 bytes

    q2 = np.zeros(256, np.int32)
    for h in range(2):
        lo_a = ql2[64 * h: 64 * h + 32]           # r0 | r2
        lo_b = ql2[64 * h + 32: 64 * h + 64]      # r1 | r3
        hb = qh2[32 * h: 32 * h + 32]             # the top 2 bits of all four runs
        base = 128 * h

        #   low 4 bits (& 15 or >> 4)  |  top 2 bits: slide this run's pair down (>> 0/2/4/6),
        #   keep 2 bits (& 3), put them back above the low 4 (<< 4)
        q2[base + 0: base + 32] = (lo_a & 15) | (((hb >> 0) & 3) << 4)    # r0
        q2[base + 32: base + 64] = (lo_b & 15) | (((hb >> 2) & 3) << 4)   # r1
        q2[base + 64: base + 96] = (lo_a >> 4) | (((hb >> 4) & 3) << 4)   # r2
        q2[base + 96: base + 128] = (lo_b >> 4) | (((hb >> 6) & 3) << 4)  # r3

    w2 = (d2 * sc2).repeat(16) * (q2 - 32)
    check_with_gguf(block, "Q6_K", w2)

if __name__ == "__main__":
    print("q8_0")
    q8_0()

    print("q4_k")
    q4_k()

    print("q5_k")
    q5_k()

    print("q6_k")
    q6_k()