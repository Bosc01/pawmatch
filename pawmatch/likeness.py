"""Does accuracy hold when the two photos of a dog do not look alike?

DogFaceNet has near-identical photos of the same dog, and a lost-dog report would not.
This splits the published rank-1 of the study by how alike each query and its dog's
gallery photo look in plain pixels. Protocol: decisions.md, 2026-12-27, fixed before any
accuracy was read this way.

It reads the embeddings that the study saved when it opened the locked test set. No model
runs, nothing is chosen, and the overall scores must equal the published ones.

Usage: python -m pawmatch.likeness [CONFIG]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from pawmatch import data, evaluate, metrics, study

OUT = Path("results/photo_likeness.json")
FIFTHS = 5
UNRELATED = 0.99  # look-alikes score above this quantile of photo pairs of different dogs
CROPS = [(24 + dx - s, 24 + dy - s, 200 + dx + s, 200 + dy + s)
         for s in (-10, 0, 10) for dx in (-14, 0, 14) for dy in (-14, 0, 14)]


def thumb(im, box):
    v = np.asarray(im.crop(box).resize((24, 24), Image.BILINEAR), np.float32).reshape(-1, 3)
    v = (v - v.mean(0)).ravel()
    return v / (np.linalg.norm(v) + 1e-6)


def thumbs(paths):
    """One centre thumbnail and 27 shifted or zoomed ones for each photo."""
    base, crops = [], []
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
        base.append(thumb(im, (24, 24, 200, 200)))
        crops.append([thumb(im, b) for b in CROPS])
    return np.array(base), np.array(crops)


def likeness(base, crops):
    """Photos x photos: the best color correlation over the crops, in either direction."""
    best = np.full((len(base), len(base)), -1, np.float32)
    for k in range(len(CROPS)):
        np.maximum(best, base @ crops[:, k].T, out=best)
    return np.maximum(best, best.T)


def fifths(scores):
    """0 for the least alike fifth of the queries up to 4 for the most alike, in equal parts."""
    order = np.empty(len(scores), int)
    order[np.argsort(scores, kind="stable")] = np.arange(len(scores))
    return order * FIFTHS // len(scores)


def look_alike_limit(items):
    """Set on validation dogs: only 1% of photo pairs of different dogs look this alike."""
    dogs = np.array([d for _, d in items])
    pairs = np.triu(dogs[:, None] != dogs[None], 1)
    return float(np.quantile(likeness(*thumbs([p for p, _ in items]))[pairs], UNRELATED))


def breakdown(right, alike, limit, dogs, n_boot, seed):
    """right is {model: right or wrong per query, averaged over seeds}."""
    part = fifths(alike)
    groups = {"all": np.ones(len(alike), bool), "without_look_alikes": alike <= limit,
              **{f"fifth_{k + 1}": part == k for k in range(FIFTHS)}}
    out, tests = {}, []
    for name, rows in groups.items():
        out[name] = {"queries": int(rows.sum()), "dogs": len(set(dogs[rows])),
                     "likeness_range": [float(alike[rows].min()), float(alike[rows].max())],
                     "rank1": {m: evaluate._score(v[rows], dogs[rows], n_boot, seed) for m, v in right.items()}}
        if name != "all":  # tested in the study
            tests += [{"group": name, "a": arm, "b": "frozen",
                       "difference": float((right[arm] - right["frozen"])[rows].mean()),
                       "p": metrics.paired_permutation_p(right[arm][rows], right["frozen"][rows], dogs[rows])}
                      for arm in study.ARMS]
    for t, p in zip(tests, metrics.benjamini_hochberg([t["p"] for t in tests])):
        t["p_bh"], t["significant_at_0.05"] = float(p), bool(p < 0.05)
    return out, tests


def main(config="configs/dogfacenet_train.toml"):
    cfg = data.load_config(config)
    splits, sha = data.load_splits(cfg)
    published, seed = json.loads(study.RESULT.read_text()), cfg["protocol"]["seed"]
    items = splits["test"]
    dogs = np.array([d for _, d in items])
    g, q, _ = data.gallery_query(items, seed)
    right = {}
    for m, v in published["models"].items():
        runs = [np.load(cfg["cache_dir"] / "study" / f"test_{m}_{s}.npz")["emb"]
                for s in (published["seeds"] if m in study.ARMS else [0])]
        right[m] = np.mean([evaluate._ranks(e[q], dogs[q], e[g], dogs[g]) == 1 for e in runs], axis=0)
        if abs(right[m].mean() - v["rank1"]["value"]) > 1e-12 or sha != published["split_sha256"]:
            sys.exit(f"{m}: the saved embeddings do not give the published rank-1")
    gallery_of = {dogs[i]: i for i in g}
    alike = likeness(*thumbs([p for p, _ in items]))[q, [gallery_of[dogs[i]] for i in q]]
    limit = look_alike_limit(splits["val_a"] + splits["val_b"])
    groups, tests = breakdown(right, alike, limit, dogs[q], cfg["protocol"]["bootstrap"], seed)
    study.write(OUT, {
        "what": "rank-1 of the DogFaceNet study, split by how alike the query and its dog's gallery photo look in plain "
                "pixels. Fifth 1 is the least alike. A breakdown of the published test, decided on after it was opened.",
        "source": study.RESULT.as_posix(), "split_sha256": sha,
        "look_alike_limit": {"value": limit, "set_on": "validation dogs", "quantile_of_different_dog_pairs": UNRELATED},
        "groups": groups, "tests": {"correction": f"Benjamini-Hochberg across all {len(tests)} tests", "results": tests},
        "hardware": evaluate.hardware(), "code_commit": evaluate.commit(("pawmatch",))})


if __name__ == "__main__":
    main(*sys.argv[1:])
