#!/usr/bin/env python3
"""grade_stitch.py — P1 grade pass over .bb64 raw negatives (GIGARENDER P1).

Operators (per GIGARENDER_PROPOSAL v2 §5.2 + DEEPRESEARCH_SYNTHESIS §4):
  G        global per-channel clipped EQ — exact port of the renderer's
           k_eq_finalize/k_tonemap math (occupied-span clip redistribution,
           CDF lerp in log2 space). The bottled nebular print.
  L-pow    SNR-capped shared-field local term, power-law (review constants:
           gamma_local 2.0, headroom h, gain cap, count floor).
  L-lup    same shared field, Lupton 2004 exact-ratio color:
           out_c = (d_c / W) * asinh(Q*x)/(Q*x), x = d_R / W
           — multiplicative shared scaling preserves hue ratios exactly.
  out = (1-w) * G + w * L      (w = 0 -> pure EQ print)

All statistics are computed ONCE over the full composite (L4): pass A builds
the EQ CDFs + the /8 block-mean R field (blurred at constant c-units scale);
pass B streams rows and emits 8-bit PNGs (downsample and/or native crops).

Usage:
  python tools/grade_stitch.py neg.bb64 --mode eq|pow|lup --w 0.35
      [--down 3840] [--crop re,im,size] [--out PATH.png]
      [--clip 4] [--gamma 4] [--headroom 3] [--q 8] [--gain-cap 32]
      [--floor 25] [--field-c 0.02]
"""
import argparse
import struct
import sys

import numpy as np

try:
    from PIL import Image
except ImportError:
    sys.exit("needs Pillow: pip install pillow")

HDR = 256
BINS = 512


def read_header(f):
    h = f.read(HDR)
    if h[:8] != b"BBROT64\x00":
        sys.exit("bad magic")
    W, H = struct.unpack_from("<II", h, 16)
    cx, cy, scale = struct.unpack_from("<ddd", h, 48)
    (hist_scale,) = struct.unpack_from("<Q", h, 104)
    (halve,) = struct.unpack_from("<I", h, 128)
    if halve != 0:
        sys.exit("halve_exponent != 0 (L9)")
    return W, H, (cx, cy, scale), float(hist_scale)


def rows(f, W, H, chunk=256):
    f.seek(HDR)
    per = W * 4
    for y0 in range(0, H, chunk):
        n = min(chunk, H - y0)
        a = np.fromfile(f, dtype=np.uint64, count=n * per).reshape(n, W, 4)
        yield y0, a


def eq_cdf(bins_, clip_limit):
    """Exact port of k_eq_finalize: occupied-span clip + redistribute + CDF."""
    total = bins_.sum()
    if total <= 0:
        return np.linspace(0, 1, BINS)
    nz = np.nonzero(bins_)[0]
    lo, hi = nz[0], nz[-1]
    span = hi - lo + 1
    cap = clip_limit * total / span
    clipped = np.minimum(bins_.astype(np.float64), cap)
    excess = total - clipped.sum()
    val = clipped.copy()
    val[lo:hi + 1] += excess / span
    cdf = np.cumsum(val)
    return cdf / max(cdf[-1], 1e-9)


def eq_apply(v, cdf):
    """k_tonemap port: t = lerp(cdf) at x = log2(1+v)*8, v==0 -> 0."""
    x = np.log2(1.0 + v) * 8.0
    b = np.minimum(x.astype(np.int32), BINS - 1)
    frac = np.minimum(x - b, 1.0)
    c0 = np.where(b > 0, cdf[np.maximum(b - 1, 0)], 0.0)
    c1 = cdf[b]
    t = c0 + (c1 - c0) * frac
    return np.where(v > 0, np.clip(t, 0.0, 1.0), 0.0)


def gaussian_blur2d(a, sigma):
    """Separable Gaussian via numpy (no scipy dependency)."""
    if sigma <= 0:
        return a
    r = max(int(3 * sigma), 1)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(a, ((r, r), (0, 0)), mode="edge")
    a = np.einsum("k,kij->ij", k,
                  np.lib.stride_tricks.sliding_window_view(pad, len(k), axis=0)
                  .transpose(2, 0, 1))
    pad = np.pad(a, ((0, 0), (r, r)), mode="edge")
    a = np.einsum("k,ijk->ij", k,
                  np.lib.stride_tricks.sliding_window_view(pad, len(k), axis=1))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("neg")
    ap.add_argument("--mode", choices=["eq", "pow", "lup"], default="eq")
    ap.add_argument("--w", type=float, default=0.35)
    ap.add_argument("--clip", type=float, default=4.0)
    ap.add_argument("--gamma", type=float, default=4.0)
    ap.add_argument("--headroom", type=float, default=3.0)
    ap.add_argument("--gamma-local", type=float, default=2.0)
    ap.add_argument("--q", type=float, default=8.0)
    ap.add_argument("--gain-cap", type=float, default=32.0)
    ap.add_argument("--floor", type=float, default=25.0)   # uniform counts
    ap.add_argument("--field-c", type=float, default=0.02) # field scale, c-units
    ap.add_argument("--down", type=int, default=0)         # downsample width
    ap.add_argument("--crop", default="")                  # re,im,size native crop
    ap.add_argument("--out", default="graded.png")
    args = ap.parse_args()

    with open(args.neg, "rb") as f:
        W, H, (cx, cy, scale), hs = read_header(f)

        # ---- pass A: global stats (L4 — once, over the composite) ----
        BLK = 8
        bw, bh = W // BLK, H // BLK
        field = np.zeros((bh, bw), np.float64)
        bins3 = np.zeros((3, BINS), np.int64)
        gmax_r = 0.0
        for y0, a in rows(f, W, H):
            d = a[:, :, :3].astype(np.float64) / hs        # descaled counts
            for ch in range(3):
                v = d[:, :, ch]
                x = (np.log2(1.0 + v[v > 0] * hs) * 8.0).astype(np.int32)
                np.add.at(bins3[ch], np.minimum(x, BINS - 1), 1)
            gmax_r = max(gmax_r, d[:, :, 0].max())
            # block-mean of R into the /8 field
            n = (y0 // BLK)
            rblk = d[: (d.shape[0] // BLK) * BLK, : bw * BLK, 0]
            if rblk.shape[0]:
                fb = rblk.reshape(rblk.shape[0] // BLK, BLK, bw, BLK).mean(axis=(1, 3))
                field[n:n + fb.shape[0]] = fb
        cdfs = [eq_cdf(bins3[ch], args.clip) for ch in range(3)]

        # shared W field from R (L5), constant c-units scale (review §11.4)
        pitch = 2.0 * scale / H                            # c-units per pixel
        sigma_blocks = (args.field_c / pitch) / BLK
        field = gaussian_blur2d(field, sigma_blocks)
        Wfld = args.headroom * field
        Wfld = np.maximum(Wfld, args.floor)                # SNR cap (L6)
        Wfld = np.maximum(Wfld, gmax_r / args.gain_cap)    # gain cap

        # ---- pass B: grade ----
        if args.crop:
            re_, im_, size = [float(t) for t in args.crop.split(",")]
            size = int(size)
            aspect = W / H
            u = 0.5 + (im_ - cy) / (2.0 * scale * aspect)
            v = 0.5 + (cx - re_) / (2.0 * scale)
            px, py = int(u * W), int(v * H)
            x0, y0c = max(px - size // 2, 0), max(py - size // 2, 0)
            x1, y1c = min(x0 + size, W), min(y0c + size, H)
            print(f"  crop ({re_}, {im_}) -> px ({px},{py}) [{x0}:{x1}, {y0c}:{y1c}]")
        out_rows = []
        eqg = max(args.gamma, 0.05) * 0.25
        for y0, a in rows(f, W, H):
            d = a[:, :, :3].astype(np.float64) / hs
            if args.crop:
                if y0 + d.shape[0] <= y0c or y0 >= y1c:
                    continue
                r0, r1 = max(y0c - y0, 0), min(y1c - y0, d.shape[0])
                d = d[r0:r1, x0:x1]
                fy0 = (y0 + r0)
            else:
                fy0 = y0
            # G: exact EQ print
            G = np.stack([eq_apply(d[:, :, ch] * hs, cdfs[ch]) ** eqg
                          for ch in range(3)], axis=-1)
            if args.mode == "eq" or args.w <= 0:
                out = G
            else:
                # upsample the W field rows for this block
                yy = (np.arange(fy0, fy0 + d.shape[0]) // BLK).clip(0, bh - 1)
                xx = (np.arange(x0 if args.crop else 0,
                                (x1 if args.crop else W)) // BLK).clip(0, bw - 1)
                Wl = Wfld[yy][:, xx]
                if args.mode == "pow":
                    L = np.clip(d / Wl[:, :, None], 0, 1) ** (1.0 / args.gamma_local)
                else:  # lup — Lupton exact-ratio shared scaling
                    x = np.maximum(d[:, :, 0] / Wl, 1e-12)
                    fI = np.arcsinh(args.q * x) / (args.q * x)
                    L = np.clip((d / Wl[:, :, None]) * fI[:, :, None], 0, 1)
                out = (1.0 - args.w) * G + args.w * L
            out_rows.append((out * 255.0 + 0.5).astype(np.uint8))
        img = np.concatenate(out_rows, axis=0)

    img = np.flipud(img)   # match the renderer's saved orientation
    im = Image.fromarray(img, "RGB")
    if args.down and not args.crop:
        im = im.resize((args.down, int(img.shape[0] * args.down / img.shape[1])),
                       Image.LANCZOS)
    im.save(args.out)
    print(f"wrote {args.out} ({im.size[0]}x{im.size[1]}, mode={args.mode}, w={args.w})")


if __name__ == "__main__":
    main()
