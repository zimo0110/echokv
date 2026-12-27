"""Triton helpers for the read kernels (decode, dequantize).

Both read a *tile* at a time: ``TILE`` consecutive tokens of one block, for
one KV head. The page layout (tiered_cache.py) keeps a head's codes contiguous
within a chunk, so a tile is one block of 32-bit words per chunk it touches.
The tier is a compile-time constant here; callers branch on it.
"""

from __future__ import annotations

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # macOS, CPU-only installs
    HAS_TRITON = False

FP16_ONES = 0x3C003C00  # two fp16 1.0s

if HAS_TRITON:

    @triton.jit
    def block_header(pages_ptr, PS, blk):
        """A block's tier (never written -> 2, which stays inside its page) and extra chunk ids."""
        hdr = (pages_ptr + blk * PS).to(tl.pointer_type(tl.int32))
        bits = tl.load(hdr) & 255
        bits = tl.where(bits == 0, 2, bits)
        return bits, tl.load(hdr + 1), tl.load(hdr + 2), tl.load(hdr + 3)

    @triton.jit
    def pool_base(PO, chunk, CB: tl.constexpr):
        """Byte offset (from the pages pointer) of a pool chunk. ``PO`` counts units of tiered_cache.ALIGN = 64 bytes
        to fit 32 bits, so every layer runs the same compiled kernel; launches must not specialize on it."""
        return PO.to(tl.int64) * 64 + chunk.to(tl.int64) * CB

    @triton.jit
    def _chunk_base(PS, PO, blk, id0, id1, id2, J: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr):
        """Byte offset (from the pages pointer) of chunk ``J`` of a block. ``PO``: where the pool starts."""
        if J == 0:
            base = blk * PS + O_DATA
        else:
            cid = id0
            if J == 2:
                cid = id1
            if J == 3:
                cid = id2
            base = pool_base(PO, cid, CB)
        return base

    @triton.jit
    def tile_rows(PS, PO, blk, id0, id1, id2, h, T0: tl.constexpr, TILE: tl.constexpr, BITS: tl.constexpr,
                  D: tl.constexpr, BS: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr):
        """Byte offset ``[TILE]`` of each token's K codes for head ``h``; V codes are ``CB / 2`` later."""
        TPC: tl.constexpr = (2 * BS) // BITS
        t = T0 + tl.arange(0, TILE)
        base = _chunk_base(PS, PO, blk, id0, id1, id2, T0 // TPC, O_DATA, CB)
        rows = base + h * ((BS * D) // 4) + (t % TPC) * ((D * BITS) // 8)
        for i in tl.static_range(1, (TILE + TPC - 1) // TPC):  # tiles longer than a chunk (INT8)
            b_i = _chunk_base(PS, PO, blk, id0, id1, id2, T0 // TPC + i, O_DATA, CB)
            r_i = b_i + h * ((BS * D) // 4) + (t % TPC) * ((D * BITS) // 8)
            rows = tl.where(t >= T0 + i * TPC, r_i, rows)
        return rows

    @triton.jit
    def _halves(w, BITS: tl.constexpr, POS: tl.constexpr, J: tl.constexpr):
        """Codes ``2J`` and ``2J + 1`` of each word, at bit ``POS`` of its two 16-bit halves (unmasked)."""
        if POS >= J * BITS:
            y = w << (POS - J * BITS)
        else:
            y = w >> (J * BITS - POS)
        return y

    @triton.jit
    def _join4(a, b, c, d):
        return tl.interleave(tl.interleave(a, c), tl.interleave(b, d))

    @triton.jit
    def _unpack(w, base, BITS: tl.constexpr, POS: tl.constexpr):
        """Words ``[T, W]`` -> int16 ``base | code << POS`` in channel order, ``[T, W * 32 / BITS]``
        (``base`` holds the 16-bit value twice).

        Two codes per shift and mask, thanks to quant.pack's bit order.
        """
        M: tl.constexpr = (((1 << BITS) - 1) << POS) * 65537
        if BITS == 8:
            y = tl.interleave((_halves(w, 8, POS, 0) & M) | base, (_halves(w, 8, POS, 1) & M) | base)
        elif BITS == 4:
            y = _join4(
                (_halves(w, 4, POS, 0) & M) | base, (_halves(w, 4, POS, 1) & M) | base,
                (_halves(w, 4, POS, 2) & M) | base, (_halves(w, 4, POS, 3) & M) | base,
            )
        else:
            y = tl.interleave(
                _join4(
                    (_halves(w, 2, POS, 0) & M) | base, (_halves(w, 2, POS, 2) & M) | base,
                    (_halves(w, 2, POS, 4) & M) | base, (_halves(w, 2, POS, 6) & M) | base,
                ),
                _join4(
                    (_halves(w, 2, POS, 1) & M) | base, (_halves(w, 2, POS, 3) & M) | base,
                    (_halves(w, 2, POS, 5) & M) | base, (_halves(w, 2, POS, 7) & M) | base,
                ),
            )
        return tl.interleave(y.to(tl.int16), (y >> 16).to(tl.int16))

    @triton.jit
    def _load_words(pages_ptr, rows, W: tl.constexpr):
        ptr = (pages_ptr + rows).to(tl.pointer_type(tl.int32))
        return tl.load(ptr[:, None] + tl.arange(0, W)[None, :])

    @triton.jit
    def load_codes(pages_ptr, rows, D: tl.constexpr, BITS: tl.constexpr):
        """A tile's codes as int16 ``[TILE, D]``."""
        return _unpack(_load_words(pages_ptr, rows, (D * BITS) // 32), 0, BITS, 0)

    @triton.jit
    def load_ones(pages_ptr, rows, ones, D: tl.constexpr, BITS: tl.constexpr):
        """A tile's codes as fp16 ``1 + code / 2**BITS`` (exact), ``[TILE, D]``.

        The code goes straight into the top mantissa bits of 1.0, so there is
        no int-to-float conversion; users fold the constant 1 into the group's
        offset. ``ones`` is ``FP16_ONES``, passed at runtime: a mask-and-or
        instruction takes only one immediate, so a constant would cost a
        second instruction per pair of codes.
        """
        return _unpack(_load_words(pages_ptr, rows, (D * BITS) // 32), ones, BITS, 10 - BITS).to(
            tl.float16, bitcast=True
        )


def layout_consts(store) -> dict:
    """The read kernels' compile-time layout constants for ``store``."""
    L = store.layout
    o = L.offsets
    return dict(
        H=L.num_kv_heads, D=L.head_size, BS=L.block_size, KG=L.k_group, VG=L.v_group,
        O_V=o["v_stats"], O_KS=o["k_scale"], O_KM=o["k_min"], O_DATA=o["data"], CB=L.chunk_bytes,
    )
