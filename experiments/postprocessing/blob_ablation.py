"""Blob-filter ablation (phase 1, see agent-context/PHASE1_POSTPROCESSING_PLAN.md). Fold-0 model, label-free rules.

Every variant replaces only the size filter of the current pipeline:
    watertight(prob > 0.3) -> [keep rule per 26-connected blob] -> close_holes(r=5, p>=0.05) [-> optional post step]
The baseline (rule "dust20k" = keep blobs >= 20k voxels) is exactly vesuv.pipeline.probability_to_mask.

Scoring is exact but differential. The scorer sums per-tile Betti-matching counts over its 8 tiles before computing
F1 (topometrics.leaderboard / TopoScore.aggregate_reports), so only the tiles whose (mask & annotated) differ from the
baseline are re-matched; SurfaceDice and VOI are recomputed whenever anything annotated changed. Results are cached per
(volume, kept blob set, post step), so variants that agree on a volume share one job.

    .venv-metric/bin/python -m experiments.postprocessing.blob_ablation prep              # features + baseline cache
    .venv-metric/bin/python -m experiments.postprocessing.blob_ablation validate          # differential == official?
    .venv-metric/bin/python -m experiments.postprocessing.blob_ablation run [--variants a b ...]
    .venv-metric/bin/python -m experiments.postprocessing.blob_ablation summary [--variants ...]

GT is used only for scoring and for the descriptive `cat` column of the census, never inside a rule.
"""
import argparse
import hashlib
import os
import pickle
import time
from multiprocessing import Pool

import cc3d
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from vesuv.data import label_path, load_probability, load_split, read_volume
from vesuv.postprocess import make_watertight
from vesuv.topology import close_holes

PROB_DIR = "outputs/val/nnref_pred"  # fold-0 reference model only (never the fold-all model)
CENSUS = "outputs/val/component_census.csv"
OUT = "outputs/val/blob_ablation"
FEAT = f"{OUT}/features.csv"
JOBS = f"{OUT}/jobs.csv"
BIG = 20_000
MERGE_T = (0.25, 0.2, 0.15, 0.1, 0.05)
DIMS = (0, 1, 2)


# ---------------------------------------------------------------- scoring pieces (mirror topometrics.leaderboard)

def _tiles(shape):
    import topometrics.leaderboard as L
    return L._octant_slices(shape, (2, 2, 2))


def _tile_counts(pr, g, sl):
    from topometrics.toposcore import TopoScore
    r = TopoScore.compute(predictions=(~pr[sl]).astype(np.uint8), labels=(~g[sl]).astype(np.uint8), dims=DIMS,
                          weights=None)
    return {k: tuple(int(x) for x in r.counts_by_dim[k]) for k in DIMS}


def _sdice_voi(pr, g):
    import surface_distance as sd
    from topometrics.voi import compute_voi_metrics
    if not g.any() and not pr.any():
        s = 1.0
    elif g.any() ^ pr.any():
        s = 0.0
    else:
        s = float(sd.compute_surface_dice_at_tolerance(sd.compute_surface_distances(g, pr, (1.0, 1.0, 1.0)), 2.0))
    v = compute_voi_metrics(predictions=pr, labels=g, connectivity=26, use_union_mask=True,
                            score_transform="one_over_one_plus", alpha=0.3, ignore_label=None, ignore_mask=None)
    return s, v


def _combine(tile_counts, sdice, voi):
    from topometrics.toposcore import TopoScore
    tot = {k: tuple(sum(t[k][i] for t in tile_counts) for i in range(3)) for k in DIMS}
    topo = TopoScore.from_counts(tot, dims=DIMS).toposcore
    return dict(score=float(np.clip(0.3 * topo + 0.35 * sdice + 0.35 * voi.voi_score, 0, 1)), topo=topo,
                sdice=sdice, voi=voi.voi_score, voi_split=voi.voi_split, voi_merge=voi.voi_merge,
                pieces_matched=tot[0][0], pieces_pred=tot[0][1], pieces_gt=tot[0][2],
                holes_pred=tot[1][1], holes_gt=tot[1][2], cav_pred=tot[2][1])


# ---------------------------------------------------------------- masks

def _load(vid):
    prob = load_probability(f"{PROB_DIR}/{vid}.npz")
    gt = read_volume(label_path(vid))
    wt = make_watertight(prob > 0.3, prob)
    lab, n = cc3d.connected_components(wt.astype(np.uint8), connectivity=26, return_N=True)
    return prob, gt, lab, n


def sliver_clean(m, k):
    """Per scorer tile (public tiling): delete 6-connected pieces of <= k voxels that touch an internal tile plane.

    These are bits of our own sheets that cross a tile plane by a few voxels; the scorer counts each as a piece.
    """
    out = m.copy()
    for sl in _tiles(m.shape):
        sub = out[sl]
        lab, n = cc3d.connected_components(sub.astype(np.uint8), connectivity=6, return_N=True)
        if not n:
            continue
        size = np.bincount(lab.ravel(), minlength=n + 1)
        plane = np.zeros(sub.shape, bool)
        for ax, s in enumerate(sl):
            idx = [slice(None)] * 3
            if s.start > 0:
                idx[ax] = 0
                plane[tuple(idx)] = True
            if s.stop < m.shape[ax]:
                idx[ax] = -1
                plane[tuple(idx)] = True
        touch = np.bincount(lab[plane], minlength=n + 1) > 0
        drop = touch & (size <= k)
        drop[0] = False
        sub[drop[lab]] = False
    return out


POSTS = {"": None, "sliver10": lambda m: sliver_clean(m, 10), "sliver100": lambda m: sliver_clean(m, 100)}


def build_mask(prob, lab, keep_ids, post=""):
    keep = np.zeros(lab.max() + 1, bool)
    keep[np.asarray(keep_ids, int)] = True
    keep[0] = False
    m = close_holes(keep[lab], prob, 5, 0.05)
    return POSTS[post](m) if POSTS[post] else m


# ---------------------------------------------------------------- prep: extra features + baseline cache

def _extra_features(prob, lab, n, size):
    """Label-free context features for every blob < 20k (big blobs get NaN)."""
    big_ids = np.flatnonzero(size >= BIG)
    big_ids = big_ids[big_ids > 0]  # label 0 is the background
    isbig = np.zeros(n + 1, bool)
    isbig[big_ids] = True
    big = isbig[lab]
    rows = {}
    # merge level: the highest lower threshold at which the blob joins a big blob (26-connected)
    joined_at = np.zeros(n + 1)
    anyvox = ndi.minimum(np.arange(lab.size).reshape(lab.shape), lab, np.arange(1, n + 1)).astype(np.int64)
    for t in sorted(MERGE_T):  # ascending, so higher thresholds overwrite
        lt = cc3d.connected_components((prob > t) | (lab > 0), connectivity=26)
        has_big = np.zeros(lt.max() + 1, bool)
        has_big[np.unique(lt[big])] = True
        j = has_big[lt.ravel()[anyvox]]
        joined_at[1:][j] = t
    if len(big_ids):
        bb = cc3d.statistics(lab)["bounding_boxes"]
    for c in range(1, n + 1):
        if size[c] >= BIG:
            continue
        r = dict(merge_t=joined_at[c])
        if len(big_ids):
            bz = bb[c]
            ext = [s.stop - s.start for s in bz]
            r["ext_max"] = max(ext)
            M = 30
            cs = tuple(slice(max(s.start - M, 0), min(s.stop + M, d)) for s, d in zip(bz, lab.shape))
            L, B = lab[cs], big[cs]
            own = L == c
            if B.any():
                dist, idx = ndi.distance_transform_edt(~B, return_indices=True)
                k = np.argmin(np.where(own, dist, np.inf))
                kz = np.unravel_index(k, own.shape)
                d1 = float(dist[kz])
                q = tuple(int(ix[kz]) for ix in idx)
                near = L[q]
                other = B & (L != near)
                d2 = float(ndi.distance_transform_edt(~other)[own].min()) if other.any() else np.inf
                # local normal of the nearest big sheet around q (PCA of its voxels within radius 6)
                w = tuple(slice(max(a - 6, 0), a + 7) for a in q)
                pts = np.argwhere(L[w] == near).astype(float)
                cop = np.nan
                if len(pts) >= 10:
                    ev, evec = np.linalg.eigh(np.cov(pts.T))
                    nrm = evec[:, 0]
                    v = np.argwhere(own).mean(0) - np.array(q, float)
                    cop = abs(v @ nrm) / max(np.linalg.norm(v), 1.0)
                r.update(d1=d1, d2=d2, coplanar=cop)
            else:
                r.update(d1=np.inf, d2=np.inf, coplanar=np.nan)
        rows[c] = r
    big_med = float(np.median(size[big_ids])) if len(big_ids) else float(BIG)
    return rows, big_med


def prep_volume(vid):
    t0 = time.time()
    prob, gt, lab, n = _load(vid)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    extra, big_med = _extra_features(prob, lab, n, size)
    base_ids = np.flatnonzero(size >= BIG)
    base_ids = base_ids[base_ids > 0]
    m = build_mask(prob, lab, base_ids)
    ann = gt != 2
    pr, g = m & ann, gt == 1
    tiles = [_tile_counts(pr, g, sl) for sl in _tiles(pr.shape)]
    sdice, voi = _sdice_voi(pr, g)
    res = _combine(tiles, sdice, voi)
    np.savez_compressed(f"{OUT}/cache/{vid}.npz", pr=np.packbits(pr))
    with open(f"{OUT}/cache/{vid}.pkl", "wb") as f:
        pickle.dump(dict(tiles=tiles, res=res, key=_key(base_ids, "")), f)
    rows = [dict(id=vid, comp=c, big_med=big_med, **r) for c, r in extra.items()]
    print(f"prep {vid} {time.time() - t0:.0f}s score {res['score']:.4f}", flush=True)
    return rows


# ---------------------------------------------------------------- jobs

def _key(ids, post):
    return hashlib.md5((",".join(map(str, sorted(int(i) for i in ids))) + "|" + post).encode()).hexdigest()[:16]


def run_job(vid, ids, post):
    t0 = time.time()
    prob, gt, lab, n = _load(vid)
    m = build_mask(prob, lab, ids, post)
    with open(f"{OUT}/cache/{vid}.pkl", "rb") as f:
        base = pickle.load(f)
    shape = gt.shape
    bpr = np.unpackbits(np.load(f"{OUT}/cache/{vid}.npz")["pr"], count=int(np.prod(shape))).reshape(shape).astype(bool)
    ann = gt != 2
    pr, g = m & ann, gt == 1
    tiles, changed = list(base["tiles"]), 0
    for i, sl in enumerate(_tiles(shape)):
        if (pr[sl] != bpr[sl]).any():
            tiles[i] = _tile_counts(pr, g, sl)
            changed += 1
    if changed:
        res = _combine(tiles, *_sdice_voi(pr, g))
    else:
        res = dict(base["res"])
    return dict(id=vid, key=_key(ids, post), tiles_changed=changed, vox_diff=int((pr != bpr).sum()),
                fg_full=int(m.sum()), secs=round(time.time() - t0, 1), **res)


# ---------------------------------------------------------------- rules (label-free)

def _B(d):
    return d["size"] >= BIG


def _small(d, s):
    return (d["size"] >= s) & (d["size"] < BIG)


VARIANTS = {
    "none": lambda d: d["size"] > 0,
    "dust20k": _B,
    # A. size, done better
    "size2k": lambda d: d["size"] >= 2_000,
    "size10k": lambda d: d["size"] >= 10_000,
    "size30k": lambda d: d["size"] >= 30_000,
    "border1k": lambda d: _B(d) | (d.touches_border & _small(d, 1_000)),
    "border2k": lambda d: _B(d) | (d.touches_border & _small(d, 2_000)),
    "border5k": lambda d: _B(d) | (d.touches_border & _small(d, 5_000)),
    "rel0.02": lambda d: d["size"] >= np.minimum(0.02 * d.big_med, BIG),
    "rel0.05": lambda d: d["size"] >= np.minimum(0.05 * d.big_med, BIG),
    "rel0.1": lambda d: d["size"] >= np.minimum(0.1 * d.big_med, BIG),
    "ext40": lambda d: _B(d) | ((d.ext_max >= 40) & _small(d, 500)),
    "ext60": lambda d: _B(d) | ((d.ext_max >= 60) & _small(d, 500)),
    "ext80": lambda d: _B(d) | ((d.ext_max >= 80) & _small(d, 500)),
    # B. confidence
    "hyst0.5": lambda d: d.p_max >= 0.5,
    "hyst0.7": lambda d: d.p_max >= 0.7,
    "hyst0.9": lambda d: d.p_max >= 0.9,
    "hb0.5s500": lambda d: _B(d) | ((d.p_max >= 0.5) & _small(d, 500)),
    "hb0.5s2k": lambda d: _B(d) | ((d.p_max >= 0.5) & _small(d, 2_000)),
    "hb0.7s500": lambda d: _B(d) | ((d.p_max >= 0.7) & _small(d, 500)),
    "hb0.7s2k": lambda d: _B(d) | ((d.p_max >= 0.7) & _small(d, 2_000)),
    "core0.1": lambda d: _B(d) | ((d.p_hi >= 0.1) & _small(d, 500)),
    "core0.3": lambda d: _B(d) | ((d.p_hi >= 0.3) & _small(d, 500)),
    "contrast0.3": lambda d: _B(d) | ((d.p_mean - d.shell_p >= 0.3) & _small(d, 500)),
    "contrast0.4": lambda d: _B(d) | ((d.p_mean - d.shell_p >= 0.4) & _small(d, 500)),
    # C. shape
    "thick2": lambda d: _B(d) | ((d.edt_max >= 2) & _small(d, 500)),
    "thick2s2k": lambda d: _B(d) | ((d.edt_max >= 2) & _small(d, 2_000)),
    "plan0.3": lambda d: _B(d) | ((d.planarity >= 0.3) & _small(d, 500)),
    "plan0.5": lambda d: _B(d) | ((d.planarity >= 0.5) & _small(d, 500)),
    "orient": lambda d: _B(d) | ((d.normal_z < 0.5) & _small(d, 2_000)),
    # D. context
    "notmid": lambda d: _B(d) | ((d.d1 / d.d2 < 0.6) & _small(d, 500)),
    "coplanar": lambda d: _B(d) | ((d.coplanar <= 0.3) & (d.d1 <= 15) & _small(d, 500)),
    "attached0.2": lambda d: _B(d) | ((d.merge_t >= 0.2) & _small(d, 500)),
    "isolated0.15": lambda d: _B(d) | ((d.merge_t < 0.15) & _small(d, 500)),
    "isolated0.1": lambda d: _B(d) | ((d.merge_t < 0.1) & _small(d, 500)),
    # E. big blobs that look unlike papyrus (user: papyrus-looking big blobs are real, keep them)
    "e_dark": lambda d: _B(d) & ~(d.img_rel < 0.85),
    "e_flat": lambda d: _B(d) & ~(d.planarity < 0.1),
    "e_weak": lambda d: _B(d) & ~(d.p_mean < 0.5),
    # F. scorer tiling (post step on the final mask)
    "sliver10": (_B, "sliver10"),
    "sliver100": (_B, "sliver100"),
    # G. combinations, defined after the first sweep (isolated + confident looked best per volume; chosen on the same
    # 79 volumes, so the scroll-split check in the summary is the overfitting guard)
    "iso_p0.9": lambda d: _B(d) | ((d.merge_t == 0) & (d.p_max >= 0.9) & _small(d, 500)),
    "iso_p0.9s2k": lambda d: _B(d) | ((d.merge_t == 0) & (d.p_max >= 0.9) & _small(d, 2_000)),
    "iso_p0.7": lambda d: _B(d) | ((d.merge_t == 0) & (d.p_max >= 0.7) & _small(d, 500)),
    "iso0.1_p0.9": lambda d: _B(d) | ((d.merge_t < 0.1) & (d.p_max >= 0.9) & _small(d, 500)),
    "iso_thick": lambda d: _B(d) | ((d.merge_t == 0) & (d.edt_max >= 2) & _small(d, 500)),
    "iso_p0.9_border": lambda d: _B(d) | ((d.merge_t == 0) & (d.p_max >= 0.9) & d.touches_border & _small(d, 500)),
    "contrast0.4+sliver10": (lambda d: _B(d) | ((d.p_mean - d.shell_p >= 0.4) & _small(d, 500)), "sliver10"),
    "core0.3+sliver10": (lambda d: _B(d) | ((d.p_hi >= 0.3) & _small(d, 500)), "sliver10"),
    "contrast0.4_iso": lambda d: _B(d) | ((d.p_mean - d.shell_p >= 0.4) & (d.merge_t < 0.1) & _small(d, 500)),
    "contrast0.4_iso+sliver10": (lambda d: _B(d) | ((d.p_mean - d.shell_p >= 0.4) & (d.merge_t < 0.1)
                                                    & _small(d, 500)), "sliver10"),
}

STAGE2 = ["iso_p0.9", "iso_p0.9s2k", "iso_p0.7", "iso0.1_p0.9", "iso_thick", "iso_p0.9_border",
          "contrast0.4+sliver10", "core0.3+sliver10", "contrast0.4_iso", "contrast0.4_iso+sliver10"]


def keep_sets(name, feats):
    rule = VARIANTS[name]
    rule, post = rule if isinstance(rule, tuple) else (rule, "")
    out = {}
    for vid, d in feats.groupby("id"):
        k = rule(d).fillna(False).to_numpy(bool)
        out[vid] = (tuple(int(c) for c in d.comp.to_numpy()[k]), post)
    return out


def load_feats():
    cen = pd.read_csv(CENSUS)
    ext = pd.read_csv(FEAT)
    return cen.merge(ext, on=["id", "comp"], how="left").assign(
        big_med=lambda d: d.groupby("id").big_med.transform(lambda s: s.dropna().iloc[0] if s.notna().any() else BIG))


# ---------------------------------------------------------------- commands

def cmd_prep(a):
    os.makedirs(f"{OUT}/cache", exist_ok=True)
    with Pool(a.workers) as p:
        rows = [r for rs in p.map(prep_volume, load_split("val"), chunksize=1) for r in rs]
    pd.DataFrame(rows).to_csv(FEAT, index=False)
    print("features ->", FEAT)


def _base(vid):
    with open(f"{OUT}/cache/{vid}.pkl", "rb") as f:
        return pickle.load(f)


def cmd_run(a):
    feats = load_feats()
    names = a.variants or list(VARIANTS)
    done = pd.read_csv(JOBS) if os.path.exists(JOBS) else pd.DataFrame(columns=["id", "key"])
    have = set(zip(done.id, done.key))
    jobs = {}
    for name in names:
        for vid, (ids, post) in keep_sets(name, feats).items():
            k = _key(ids, post)
            if k != _base(vid)["key"] and (vid, k) not in have:
                jobs[(vid, k)] = (vid, ids, post)
    todo = sorted(jobs.values(), key=lambda j: -len(j[1]))
    print(f"{len(names)} variants -> {len(todo)} new jobs", flush=True)
    t0 = time.time()
    if todo:
        with Pool(a.workers) as p:
            buf, n_done = [], 0
            for r in p.imap_unordered(_star, todo, chunksize=1):
                buf.append(r)
                n_done += 1
                if len(buf) >= 20:
                    _append(buf)
                    buf = []
                    print(f"  {n_done}/{len(todo)} jobs, {time.time() - t0:.0f}s", flush=True)
            _append(buf)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    summary(names)


def _star(job):
    return run_job(*job)


def _append(rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(JOBS, mode="a", header=not os.path.exists(JOBS), index=False)


def per_volume(names):
    feats = load_feats()
    jobs = pd.read_csv(JOBS).drop_duplicates(["id", "key"]).set_index(["id", "key"]) if os.path.exists(JOBS) else None
    rows = []
    for name in names:
        for vid, (ids, post) in keep_sets(name, feats).items():
            b = _base(vid)
            k = _key(ids, post)
            r = dict(b["res"]) if k == b["key"] else jobs.loc[(vid, k)].to_dict()
            rows.append(dict(variant=name, id=vid, kept=len(ids), **{c: r[c] for c in (
                "score", "topo", "sdice", "voi", "pieces_matched", "pieces_pred", "holes_pred", "cav_pred")}))
    return pd.DataFrame(rows)


def summary(names, out=f"{OUT}/summary.csv"):
    d = per_volume(names)
    scroll = pd.read_csv("data/raw/train.csv").set_index("id").scroll_id
    base = d[d.variant == "dust20k"].set_index("id").score
    rng = np.random.default_rng(0)
    rows = []
    for name, g in d.groupby("variant", sort=False):
        g = g.set_index("id")
        delta = g.score - base.loc[g.index]
        boot = [delta.iloc[rng.integers(len(delta), size=len(delta))].mean() for _ in range(2000)]
        s34 = scroll.loc[delta.index] == 34117
        rows.append(dict(variant=name, score=g.score.mean(), delta=delta.mean(), ci_lo=np.percentile(boot, 2.5),
                         ci_hi=np.percentile(boot, 97.5), up=int((delta > 0.001).sum()), down=int((delta < -0.001).sum()),
                         worst=delta.min(), best=delta.max(), d_34117=delta[s34].mean(), d_other=delta[~s34].mean(),
                         topo=g.topo.mean(), sdice=g.sdice.mean(), voi=g.voi.mean(),
                         pieces_matched=g.pieces_matched.mean(), pieces=g.pieces_pred.mean(), holes=g.holes_pred.mean()))
    s = pd.DataFrame(rows).sort_values("delta", ascending=False)
    s.to_csv(out, index=False)
    d.to_csv(f"{OUT}/per_volume.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(4).to_string(index=False))
    return s


def cmd_validate(a):
    """Differential result vs the official scorer on the full mask, a few volumes x variants with real changes."""
    feats = load_feats()
    picks = []
    for name in ("border2k", "hb0.5s500", "sliver100", "e_dark", "none"):
        for vid, (ids, post) in keep_sets(name, feats).items():
            if _key(ids, post) != _base(vid)["key"]:
                picks.append((vid, ids, post, name))
                if sum(p[3] == name for p in picks) >= 2:
                    break
    picks = picks[:8]
    with Pool(len(picks)) as p:
        for r in p.map(_one_validate, picks):
            print(r, "OK" if abs(r[3] - r[4]) < 1e-9 and r[5] == r[6] else "MISMATCH")


def _one_validate(job):
    from vesuv.metric import score_volume
    vid, ids, post, name = job
    diff = run_job(vid, ids, post)
    prob, gt, lab, n = _load(vid)
    off = score_volume(build_mask(prob, lab, ids, post), gt)
    return name, vid, diff["tiles_changed"], diff["score"], off["score"], diff["pieces_pred"], off["pieces_pred"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "validate", "run", "summary"))
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.cmd == "prep":
        cmd_prep(a)
    elif a.cmd == "validate":
        cmd_validate(a)
    elif a.cmd == "run":
        cmd_run(a)
    else:
        summary(a.variants or list(VARIANTS))
