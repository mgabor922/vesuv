"""Holes ablation (phase 1, see agent-context/PHASE1_HOLES_PLAN.md). Fold-0 model, label-free variants.

Variants are chains of steps joined by '+', applied to the current pipeline's mask (thr 0.3 + watertight + dust 20k):
  tc{r}[_p{p}][_k][_w][_nf]   topological closing (topo_close.py): radius r, gate p >= p, k = keep the input's own
                              cavities, w = whole volume instead of per scorer tile, nf = no cavity fill
  pp{d}[_m{n}]                persistence patch + peel on the holes still open: patch = voxels the threshold drop to
                              p_close (>= 0.3 - d) adds at the hole, <= n voxels, touching one piece; then peel it back
                              to a membrane (simple-point removal) and fill cavities
  pin{d}[_m{n}]               persistence pinhole fill without peel (hole_probe.pinhole_fill, the earlier idea #1)
  dil6p{t}                    6-connected dilation by 1 into voxels with p >= t
  tan{s}r{r}[_p{p}]           tangent-plane closing: flat disc of radius r perpendicular to the local sheet normal
                              (structure tensor of p at scale s), added voxels that would merge pieces dropped
  area{a}                     max-tree area closing of p (6-conn., area a), then the usual threshold pipeline

  fast      .venv-metric/bin/python -m experiments.postprocessing.hole_ablation fast --variants tc5 tc8 ... [--subset]
            fast Betti counts per volume -> outputs/val/hole_ablation_fast.csv (cached per variant), then the summary
            with the analytical score estimate (exact Topo counts; SDice/VOI assumed unchanged)
  summary   .venv-metric/bin/python -m experiments.postprocessing.hole_ablation summary
  official  .venv-metric/bin/python -m experiments.postprocessing.hole_ablation official --variants tc5 ...
            official scorer, all parts + merges -> outputs/val/hole_ablation_official.csv
"""
import argparse
import os
import time
from multiprocessing import Pool

import cc3d
import cripser
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from experiments.diagnostics.fast_betti import octant_slices
from experiments.postprocessing.hole_eval import PRED, combine, hole_stats, score_full, topo_from_counts
from experiments.postprocessing.topo_close import _ADJ6, _ADJ26, _IN18, _IS6, _OFF, _peel, _sorted, topo_close
from vesuv.data import label_path, load_probability, load_split, read_volume
from vesuv.pipeline import probability_to_mask
from vesuv.postprocess import make_watertight

FAST = "outputs/val/hole_ablation_fast.csv"
OFFICIAL = "outputs/val/hole_ablation_official.csv"
BASE = "outputs/val/holes_baseline.csv"


# ---------------------------------------------------------------- steps

def peel_added(a, orig, prob):
    """Remove voxels of a & ~orig that are simple (lowest p first), per scorer tile, so the topology a has stays."""
    out = a.copy()
    for sl in octant_slices(a.shape):
        t = np.pad(out[sl], 1)
        o = np.pad(orig[sl], 1)
        pp = np.pad(prob[sl], 1)
        c = np.argwhere(t & ~o)
        if len(c):
            _peel(t, _sorted(c, pp[t & ~o], False), _OFF, _IS6, _IN18, _ADJ6, _ADJ26)
        out[sl] = t[1:-1, 1:-1, 1:-1]
    return out


def persistence_patch(m, prob, delta=0.15, max_patch=500):
    """Fill the patch of each open hole that closes at p_close >= 0.3 - delta (per tile), then peel to a membrane."""
    add = np.zeros_like(m)
    for sl in octant_slices(m.shape):
        off = np.array([s.start for s in sl])
        mt = m[sl]
        g = np.where(mt, 0.0, 1.0 - prob[sl]).astype(np.float64)
        ph = cripser.computePH(g, maxdim=1)
        ph = ph[(ph[:, 0] == 1) & (ph[:, 1] == 0) & (1.0 - ph[:, 2] >= 0.3 - delta)]
        if not len(ph):
            continue
        lab = cc3d.connected_components(mt.astype(np.uint8), connectivity=26)
        for row in ph:
            d = row[6:9].astype(int) + off
            p_close = 1.0 - row[2]
            r = 8
            cs = tuple(slice(max(c - r, 0), c + r + 1) for c in d)
            band = ~m[cs] & (prob[cs] >= p_close - 1e-6)
            bl = cc3d.connected_components(band.astype(np.uint8), connectivity=26)
            loc = tuple(int(c - s.start) for c, s in zip(d, cs))
            if not bl[loc]:
                continue
            reg = bl == bl[loc]
            if reg.sum() > max_patch:
                continue
            # pieces the patch touches (labels of this tile, looked up in global coordinates)
            ring = ndi.binary_dilation(reg, np.ones((3, 3, 3), bool)) & ~reg
            gl = tuple(slice(s.start - o, s.stop - o) for s, o in zip(cs, off))
            if any(s.start < 0 or s.stop > dim for s, dim in zip(gl, mt.shape)):
                continue  # patch crosses the tile boundary: skip (keep it simple and exact per tile)
            touch = np.unique(lab[gl][ring])
            if len(touch[touch > 0]) == 1:
                add[cs] |= reg
    if not add.any():
        return m
    a = m | add
    a = peel_added(a, m, prob)
    return ndi.binary_fill_holes(a)


def dil6_gated(m, prob, t):
    return m | (ndi.binary_dilation(m, ndi.generate_binary_structure(3, 1)) & (prob >= t))


def _directions():
    d = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
         (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]
    d = np.array(d, float)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _disc(n, r):
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1].reshape(3, -1).T.astype(float)
    keep = (np.linalg.norm(g, axis=1) <= r + 0.01) & (np.abs(g @ n) < 0.5)
    return keep.reshape((2 * r + 1,) * 3)


def tangent_close(m, prob, sigma=1.5, r=2, p_low=0.1):
    """Closing with a flat disc perpendicular to the local sheet normal (13 quantised directions)."""
    from skimage.feature import structure_tensor
    cand = ndi.binary_dilation(m, iterations=r) & ~m & (prob >= p_low)
    if not cand.any():
        return m
    A = structure_tensor(prob.astype(np.float32), sigma=sigma, order="rc")
    idx = np.nonzero(cand)
    T = np.stack([np.stack([A[0][idx], A[1][idx], A[2][idx]], -1),
                  np.stack([A[1][idx], A[3][idx], A[4][idx]], -1),
                  np.stack([A[2][idx], A[4][idx], A[5][idx]], -1)], -2)
    del A
    _, v = np.linalg.eigh(T)
    normal = v[:, :, -1]  # largest eigenvalue: the gradient direction = across the sheet
    dirs = _directions()
    q = np.abs(normal @ dirs.T).argmax(1)
    add = np.zeros_like(m)
    for k, n in enumerate(dirs):
        sel = q == k
        if not sel.any():
            continue
        closed = ndi.binary_closing(m, structure=_disc(n, r))
        pts = tuple(i[sel] for i in idx)
        add[pts] |= closed[pts]
    # drop added clusters that touch two different pieces (would merge sheets)
    lab = cc3d.connected_components(m.astype(np.uint8), connectivity=26)
    al, n_al = cc3d.connected_components(add.astype(np.uint8), connectivity=26, return_N=True)
    if n_al:
        ring = ndi.binary_dilation(add, np.ones((3, 3, 3), bool)) & m
        # for each added cluster, the set of piece labels it touches
        near = ndi.maximum_filter(al, footprint=np.ones((3, 3, 3), bool))
        pairs = np.unique(np.stack([near[ring], lab[ring]]), axis=1)
        cnt = np.bincount(pairs[0], minlength=n_al + 1)
        bad = np.nonzero(cnt >= 2)[0]
        add &= ~np.isin(al, bad)
    out = make_watertight(m | add, prob)
    return ndi.binary_fill_holes(out)


def area_close(prob, a):
    from skimage.morphology import area_closing
    u = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
    # dips are small dark basins of p; area closing raises every basin smaller than `a` voxels to its rim level
    c = area_closing(u, area_threshold=a, connectivity=1).astype(np.float32) / 255.0
    return probability_to_mask(np.maximum(c, prob), hole_radius=0)


def _opts(tok):
    """'tc5_p0.1_k' -> ('tc', '5', {'p': '0.1', 'k': ''})."""
    parts = tok.split("_")
    head = parts[0]
    i = len(head.rstrip("0123456789.r")) if not head.startswith("tan") else 3
    name, arg = head[:i], head[i:]
    opts = {}
    for p in parts[1:]:
        j = len(p.rstrip("0123456789."))
        opts[p[:j]] = p[j:]
    return name, arg, opts


def apply_variant(spec, prob, base):
    if spec == "base":
        return base
    m = base
    for tok in spec.split("+"):
        name, arg, o = _opts(tok)
        if name == "tc":
            m = topo_close(m, prob, int(arg), float(o.get("p", 0) or 0), fill_cavities="nf" not in o,
                           tiles="w" not in o, keep_cavities="k" in o)
        elif name == "pp":
            m = persistence_patch(m, prob, float(arg), int(o.get("m", 500) or 500))
        elif name == "pin":
            from experiments.postprocessing.hole_probe import pinhole_fill
            m = pinhole_fill(m, prob, float(arg), int(o.get("m", 50) or 50))
        elif name == "dil6p":
            m = dil6_gated(m, prob, float(arg))
        elif name == "tan":
            s, r = arg.split("r")
            m = tangent_close(m, prob, float(s), int(r), float(o.get("p", 0.1) or 0.1))
        elif name == "area":
            m = area_close(prob, int(arg))
        else:
            raise ValueError(spec)
    return m


# ---------------------------------------------------------------- runners

def _fast(args):
    vid, specs = args
    prob = load_probability(PRED.format(vid))
    gt = read_volume(label_path(vid))
    base = probability_to_mask(prob, hole_radius=0)
    rows = []
    for s in specs:
        t = time.time()
        m = apply_variant(s, prob, base)
        rows.append(dict(id=vid, variant=s, secs=round(time.time() - t, 1), **hole_stats(m, gt, base)))
    return rows


def merges(mask, gt):
    """Predicted 26-blobs (after the ignore cut) that overlap >= 2 GT sheets."""
    roi = gt != 2
    pl = cc3d.connected_components((mask & roi).astype(np.uint8), connectivity=26)
    gl = cc3d.connected_components((gt == 1).astype(np.uint8), connectivity=26)
    both = (pl > 0) & (gl > 0)
    pairs = np.unique(np.stack([pl[both], gl[both]]), axis=1)
    return int((np.bincount(pairs[0]) >= 2).sum()) if pairs.size else 0


def _official(args):
    vid, specs = args
    prob = load_probability(PRED.format(vid))
    gt = read_volume(label_path(vid))
    base = probability_to_mask(prob, hole_radius=0)
    rows = [dict(id=vid, variant="base", merges=merges(base, gt))]
    for s in specs:
        m = apply_variant(s, prob, base)
        rows.append(dict(id=vid, variant=s, merges=merges(m, gt), **score_full(m, gt), **hole_stats(m, gt, base)))
    return rows


def estimate(fast: pd.DataFrame) -> pd.DataFrame:
    """Per volume and variant: the scorer's score with the variant's Betti counts, everything else from the baseline."""
    b = pd.read_csv(BASE).set_index("id")
    out = []
    for v, g in fast.groupby("variant", sort=False):
        g = g.set_index("id")
        r = b.loc[g.index].copy()
        r["holes_pred"] = g.holes_cut
        r["holes_matched"] = np.minimum(r.holes_matched, g.holes_cut)
        r["cav_pred"] = g.cav_cut
        r["cav_matched"] = np.minimum(r.cav_matched, g.cav_cut)
        r["pieces_pred"] = g.pieces_cut
        r["pieces_matched"] = np.minimum(r.pieces_matched, g.pieces_cut)
        r["topo"] = r.apply(topo_from_counts, axis=1)
        r["score"] = [combine(*x) for x in zip(r.topo, r.sdice, r.voi)]
        r["delta"] = r.score - b.loc[g.index].score
        r["variant"] = v
        for c in ("holes_cut", "holes_full", "cav_cut", "pieces_cut", "added_pct", "secs"):
            r[c] = g[c] if c in g else np.nan
        out.append(r.reset_index())
    return pd.concat(out)


def summarise(e: pd.DataFrame, b_holes_full=None) -> pd.DataFrame:
    sc = pd.read_csv("data/raw/train.csv").set_index("id").scroll_id
    base = pd.read_csv(BASE).set_index("id")
    rows = []
    rng = np.random.default_rng(0)
    for v, g in e.groupby("variant", sort=False):
        g = g.set_index("id")
        dl = g.delta
        s34 = sc.reindex(g.index) == 34117
        gt0 = g.holes_gt == 0
        bs = [dl.iloc[rng.integers(0, len(dl), len(dl))].mean() for _ in range(1000)]
        hf0 = base.holes_full.reindex(g.index)
        rows.append(dict(
            variant=v, n=len(g), est_score=g.score.mean(), delta=dl.mean(), ci_lo=np.percentile(bs, 2.5),
            ci_hi=np.percentile(bs, 97.5), topo=g.topo.mean(), up=int((dl > 1e-4).sum()), down=int((dl < -1e-4).sum()),
            worst=dl.min(), d_34117=dl[s34].mean(), d_other=dl[~s34].mean(),
            gt0_zero=int(((g.holes_cut == 0) & gt0).sum()), gt0_zero_both=int(((g.holes_cut == 0) & (g.cav_cut == 0) & gt0).sum()),
            holes_mean=g.holes_cut.mean(), holes_med=g.holes_cut.median(), full_mean=g.holes_full.mean(),
            full_med=g.holes_full.median(), full_removed_pct=100 * (1 - g.holes_full.sum() / hf0.sum()),
            cav=g.cav_cut.mean(), pieces=g.pieces_cut.mean(), added_pct=g.added_pct.mean(), secs=g.secs.mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fast", "summary", "official"])
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--subset", action="store_true", help="30 GT-0 volumes + 10 others only")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    vids = load_split("val")
    if a.subset:
        from experiments.postprocessing.hole_probe import volume_set
        g0, oth = volume_set()
        vids = g0 + oth
    if a.cmd == "fast":
        old = pd.read_csv(FAST) if os.path.exists(FAST) else pd.DataFrame(columns=["id", "variant"])
        todo = [s for s in a.variants if a.force or not (old.variant == s).any()]
        if todo:
            part = FAST.replace(".csv", f".part{os.getpid()}.csv")
            res = []
            with Pool(a.workers) as p:
                for k, rr in enumerate(p.imap_unordered(_fast, [(v, todo) for v in vids])):
                    res += rr
                    pd.DataFrame(res).to_csv(part, index=False)
                    print(f"{k + 1}/{len(vids)} volumes", flush=True)
            new = pd.DataFrame(res)
            old = pd.read_csv(FAST) if os.path.exists(FAST) else old  # re-read: another run may have written
            old = pd.concat([old[~old.variant.isin(todo)], new], ignore_index=True)
            old.to_csv(FAST, index=False)
            os.remove(part)
    if a.cmd in ("fast", "summary"):
        f = pd.read_csv(FAST)
        if a.variants:
            f = f[f.variant.isin(a.variants)]
        full = f.groupby("variant").id.transform("count") == len(load_split("val"))
        e = estimate(f[full])
        s = summarise(e)
        pd.set_option("display.width", 250)
        print(s.round(4).to_string(index=False))
        e.to_csv("outputs/val/hole_ablation_est.csv", index=False)
    if a.cmd == "official":
        with Pool(a.workers) as p:
            res = [r for rr in p.imap_unordered(_official, [(v, a.variants) for v in vids]) for r in rr]
        d = pd.DataFrame(res)
        b = pd.read_csv(BASE)
        base_rows = d[d.variant == "base"][["id", "merges"]].merge(b, on="id")
        d = pd.concat([base_rows.assign(variant="base"), d[d.variant != "base"]], ignore_index=True)
        if os.path.exists(OFFICIAL):
            old = pd.read_csv(OFFICIAL)
            d = pd.concat([old[~old.variant.isin(d.variant.unique())], d], ignore_index=True)
        d.to_csv(OFFICIAL, index=False)
        print_official(d)


def print_official(d):
    sc = pd.read_csv("data/raw/train.csv").set_index("id").scroll_id
    b = d[d.variant == "base"].set_index("id")
    rows = []
    for v, g in d.groupby("variant", sort=False):
        g = g.set_index("id").loc[b.index]
        dl = g.score - b.score
        gt_h = b.holes_gt > 0
        s34 = sc.reindex(g.index) == 34117
        rows.append(dict(variant=v, score=g.score.mean(), delta=dl.mean(), topo=g.topo.mean(), sdice=g.sdice.mean(),
                         voi=g.voi.mean(), pieces=g.pieces_pred.mean(), holes=g.holes_pred.mean(),
                         holes_med=g.holes_pred.median(), cav=g.cav_pred.mean(),
                         gt0_zero=int(((g.holes_pred == 0) & ~gt_h).sum()),
                         sdice_gtH=(g.sdice - b.sdice)[gt_h].mean(), voi_gtH=(g.voi - b.voi)[gt_h].mean(),
                         merges=g.merges.mean(), up=int((dl > 1e-4).sum()), down=int((dl < -1e-4).sum()),
                         worst=dl.min(), d_34117=dl[s34].mean(), d_other=dl[~s34].mean()))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
