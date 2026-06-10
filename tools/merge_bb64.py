#!/usr/bin/env python3
"""merge_bb64.py — sum .bb64 raw negatives (top-up merge / additivity test).

Raw tiles are additive by construction (GIGARENDER_PROPOSAL §6.4): identical
view + scales + budgets => counts and sum(w^2) both merge by summation.
Headers must agree on everything except seed/proposals; halve_exponent must
be 0 (L9); differing mixture hashes are allowed (different passes) but a zero
hash earns a warning.

Usage: python tools/merge_bb64.py out.bb64 in1.bb64 in2.bb64 [...]
"""
import struct
import sys

import numpy as np

HDR = 256
CMP_SLICES = [(16, 96), (104, 120), (128, 136), (168, 184)]  # dims/views, scales, halve/lambda, budgets/flags


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    out, ins = sys.argv[1], sys.argv[2:]

    ref_hdr = None
    total = None
    proposals = 0
    for path in ins:
        with open(path, "rb") as f:
            h = f.read(HDR)
            if h[:8] != b"BBROT64\x00":
                sys.exit(f"{path}: bad magic")
            (halve,) = struct.unpack_from("<I", h, 128)
            if halve != 0:
                sys.exit(f"{path}: halve_exponent != 0 violates L9")
            if h[136:168] == b"\x00" * 32:
                print(f"  warning: {path} has zero mixture hash (adaptive run)")
            if ref_hdr is None:
                ref_hdr = h
            else:
                for a, b in CMP_SLICES:
                    if h[a:b] != ref_hdr[a:b]:
                        sys.exit(f"{path}: header mismatch at bytes [{a},{b}) — "
                                 f"not mergeable (L4/L9)")
            W, H = struct.unpack_from("<II", h, 16)
            (p,) = struct.unpack_from("<Q", h, 96)
            proposals += p
            data = np.fromfile(f, dtype=np.uint64, count=W * H * 4)
            total = data if total is None else total + data
        print(f"  + {path} ({p:,} proposals)")

    hdr = bytearray(ref_hdr)
    struct.pack_into("<Q", hdr, 96, proposals)
    with open(out, "wb") as f:
        f.write(hdr)
        total.tofile(f)
    print(f"= {out} ({proposals:,} proposals, {total.nbytes/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
