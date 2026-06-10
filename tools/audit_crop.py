#!/usr/bin/env python3
"""audit_crop.py — the Stage-0 discriminator for .bb64 raw negatives.

GIGARENDER_PROPOSAL.md L2/L10: decides, from data on disk, whether missing
detail is GRADE-LIMITED (effective counts present; display-layer work) or
STARVED (counts absent; sample-layer work sized by the visibility inequality
N_eff >= (k/delta)^2 in the dim member of the contrast pair).

Effective sample size per pixel (review R5): slot 3 carries sum(w^2) in
descaled^2 * w2_scale units, so N_eff_R = (sum_w_descaled)^2 / sum_w2_descaled
is EXACT for the R channel. G and B report the conservative lambda bound
N_eff >= lambda * descaled_count (safe direction; B binds the audit).

Usage:
  python tools/audit_crop.py tile.bb64 [--delta 0.25] [--k 3] [--label site]
"""
import argparse
import struct
import sys

import numpy as np

HDR = 256


def read_bb64(path):
    with open(path, "rb") as f:
        h = f.read(HDR)
        if h[:8] != b"BBROT64\x00":
            sys.exit(f"{path}: bad magic")
        (version,) = struct.unpack_from("<I", h, 8)
        W, H = struct.unpack_from("<II", h, 16)
        tile = struct.unpack_from("<IIII", h, 24)
        fullwh = struct.unpack_from("<II", h, 40)
        cx, cy, scale = struct.unpack_from("<ddd", h, 48)
        fcx, fcy, fscale = struct.unpack_from("<ddd", h, 72)
        (proposals,) = struct.unpack_from("<Q", h, 96)
        (hist_scale,) = struct.unpack_from("<Q", h, 104)
        (w2_scale,) = struct.unpack_from("<Q", h, 112)
        (seed,) = struct.unpack_from("<Q", h, 120)
        (halve,) = struct.unpack_from("<I", h, 128)
        (lam,) = struct.unpack_from("<f", h, 132)
        mix_hash = h[136:168]
        budgets = struct.unpack_from("<III", h, 168)
        (flags,) = struct.unpack_from("<I", h, 180)
        if halve != 0:
            sys.exit(f"{path}: halve_exponent={halve} != 0 violates L9")
        data = np.fromfile(f, dtype=np.uint64, count=W * H * 4).reshape(H, W, 4)
    meta = dict(version=version, W=W, H=H, tile=tile, full=fullwh,
                view=(cx, cy, scale), full_view=(fcx, fcy, fscale),
                proposals=proposals, hist_scale=hist_scale, w2_scale=w2_scale,
                seed=seed, lam=lam, budgets=budgets, flags=flags,
                mix_hash_zero=(mix_hash == b"\x00" * 32))
    return meta, data


def quartiles(a):
    if a.size == 0:
        return [0.0] * 5
    return [float(np.percentile(a, p)) for p in (25, 50, 75, 99, 100)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--delta", type=float, default=0.25)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    meta, data = read_bb64(args.bin)
    target = (args.k / args.delta) ** 2
    lam = max(meta["lam"], 1e-6)
    hs = float(meta["hist_scale"])
    w2s = float(meta["w2_scale"])

    print(f"# audit {args.label or args.bin}")
    print(f"  {meta['W']}x{meta['H']} tile {meta['tile']} of full {meta['full']}")
    print(f"  view centre=({meta['view'][0]:.12f}, {meta['view'][1]:.12f}) "
          f"scale={meta['view'][2]:.6e}")
    print(f"  proposals={meta['proposals']:,} budgets={meta['budgets']} "
          f"lambda={meta['lam']:.2f} flags={meta['flags']:#x}")
    if meta["mix_hash_zero"]:
        print("  NOTE: mixture hash is zero (adaptive single-process run; "
              "not fleet-safe until the freeze machinery ships)")
    print(f"  visibility target: N_eff >= (k/delta)^2 = {target:.0f} "
          f"(delta={args.delta}, k={args.k})")
    print()

    sw_desc = data[:, :, 0].astype(np.float64) / hs        # R channel sum(w), descaled
    sw2_desc = data[:, :, 3].astype(np.float64) / w2s      # sum(w^2), descaled^2
    have_w2 = sw2_desc.sum() > 0

    for ch, name in ((0, "R"), (1, "G"), (2, "B")):
        d = data[:, :, ch].astype(np.float64) / hs
        nz = d[d > 0]
        zero_pct = 100.0 * (1.0 - nz.size / d.size)
        q = quartiles(nz)
        if ch == 0 and have_w2:
            with np.errstate(divide="ignore", invalid="ignore"):
                neff = np.where(sw2_desc > 0, sw_desc * sw_desc / sw2_desc, 0.0)
            neff_nz = neff[d > 0]
            nq = quartiles(neff_nz)
            kind = "exact"
        else:
            neff_nz = lam * nz
            nq = quartiles(neff_nz)
            kind = f"bound (lambda*count, lambda={lam:.2f})"
        below = 100.0 * float((neff_nz < target).sum()) / max(neff_nz.size, 1)
        verdict = "GRADE-LIMITED (counts present)" if nq[1] >= target else \
                  "STARVED (sample-layer work needed)"
        print(f"  [{name}] zero={zero_pct:5.2f}%  descaled p25/50/75/99/max = "
              f"{q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}/{q[4]:.0f}")
        print(f"       N_eff ({kind}) p25/50/75 = {nq[0]:.0f}/{nq[1]:.0f}/{nq[2]:.0f}"
              f"   below-target: {below:.1f}%   -> {verdict}")
    print()
    print("  reminder: B binds (lowest budget); audit the dim structure class, "
          "never the frame average (L2).")


if __name__ == "__main__":
    main()
