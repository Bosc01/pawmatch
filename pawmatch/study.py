"""The DogFaceNet training study: does fine-tuning beat the frozen backbone?

Usage: python -m pawmatch.study CONFIG [estimate|tune|final|test|errors|all]

Protocol (decisions.md, 2026-12-22), fixed before the first run:
  tune    Both arms, every backbone learning rate in the grid, one seed. One learning
          rate and one step count are chosen for both arms by validation mAP.
  final   Both arms at the chosen settings, three new seeds.
  test    Opens the locked test set once, for the frozen model and all final runs.
  errors  Twenty wrong test matches with a contact sheet, for grouping by hand.
Finished runs are skipped and interrupted ones resume, so rerunning a stage is safe.
The test stage refuses to run a second time.
"""
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

from pawmatch import data, evaluate, metrics

ARMS = {"arcface": 0.0, "arcface_bh": 1.0}  # weight of the batch-hard term
MODEL = "dinov2_vits14"
SELECTION = Path("results/dogfacenet_study_selection.json")
RESULT = Path("results/dogfacenet_study.json")
METRICS = ("rank1", "rank5", "map_leave_one_out", "open_set_rank1", "tar")
COMPARISONS = (("arcface", "frozen"), ("arcface_bh", "frozen"), ("arcface_bh", "arcface"))
N_ERRORS = 20


def per_unit(items, emb, threshold, seed, unknown_frac):
    """{metric: (value per query or pair, its dog)} for one model, plus the achieved FAR."""
    dogs = np.array([d for _, d in items])
    g, q, _ = data.gallery_query(items, seed)
    ranks = evaluate._ranks(emb[q], dogs[q], emb[g], dogs[g])
    g_open, _, unknown = data.gallery_query(items, seed, unknown_frac)
    known = np.array([i for i in q if dogs[i] not in unknown])
    open_ranks = evaluate._ranks(emb[known], dogs[known], emb[g_open], dogs[g_open])
    rows, ap = evaluate.leave_one_out_ap(emb, dogs)
    genuine, genuine_dogs, far = evaluate.pair_scores(emb, dogs, [threshold])
    return {"rank1": (ranks == 1, dogs[q]), "rank5": (ranks <= 5, dogs[q]), "map_leave_one_out": (ap, dogs[rows]),
            "open_set_rank1": (open_ranks == 1, dogs[known]), "tar": (genuine >= threshold, genuine_dogs)}, float(far[0])


def choose(grid):
    """The (learning rate, step) with the highest validation mAP averaged over both arms.
    On a tie, fewer steps and then the lower rate win. Both arms get the same settings, so
    the mining term stays the only difference between them."""
    scores = {}
    for run in grid:
        for step, v in run["validation"].items():
            scores.setdefault((run["lr_backbone"], int(step)), {})[run["arm"]] = v["map"]
    full = {k: sum(v.values()) / len(v) for k, v in scores.items() if set(v) == set(ARMS)}
    lr, step = min(full, key=lambda k: (-full[k], k[1], k[0]))
    return {"lr_backbone": lr, "steps": step, "validation_map_mean_over_arms": full[lr, step]}


def summarize(units, n_boot, seed):
    """Frozen model and both arms, every metric. units is {model: [per_unit dict per seed]}.
    Arms report the mean over seeds, each seed, and a bootstrap over dogs of the
    seed-averaged values. Tests compare seed-averaged values, with dogs as units."""
    average = {m: {k: np.mean([u[k][0].astype(float) for u in runs], axis=0) for k in METRICS} for m, runs in units.items()}
    models = {}
    for m, runs in units.items():
        models[m] = {}
        for k in METRICS:
            seeds, groups = [float(u[k][0].mean()) for u in runs], runs[0][k][1]
            models[m][k] = {**evaluate._score(average[m][k], groups, n_boot, seed)}
            if len(seeds) > 1:
                models[m][k].update(per_seed=seeds, seed_std=float(np.std(seeds, ddof=1)))
    tests = [{"a": a, "b": b, "metric": k, "difference": float(average[a][k].mean() - average[b][k].mean()),
              "p": metrics.paired_permutation_p(average[a][k], average[b][k], units[a][0][k][1])}
             for a, b in COMPARISONS for k in METRICS]
    for t, p in zip(tests, metrics.benjamini_hochberg([t["p"] for t in tests])):
        t["p_bh"], t["significant_at_0.05"] = float(p), bool(p < 0.05)
    return models, tests


def headline(models, tests):
    """One sentence on whether either arm beat the frozen model on rank-1. It reports a loss
    or a null result as plainly as a win."""
    parts = []
    for arm in ARMS:
        t = next(t for t in tests if (t["a"], t["b"], t["metric"]) == (arm, "frozen", "rank1"))
        word = "no significant change from" if not t["significant_at_0.05"] else "above" if t["difference"] > 0 else "below"
        parts.append(f"{arm} {100 * models[arm]['rank1']['value']:.2f}% ({word} frozen)")
    return f"Rank-1 on the locked test set: frozen {100 * models['frozen']['rank1']['value']:.2f}%, " + ", ".join(parts) + "."


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    print(path)


class Study:
    def __init__(self, config):
        self.cfg = data.load_config(config)
        self.s, self.p = self.cfg["study"], self.cfg["protocol"]
        self.splits, self.sha = data.load_splits(self.cfg)
        self.dir = self.cfg["cache_dir"] / "study"
        # The locked test set is not read by tune or final: they see only these two lists.
        self.train_items, self.val_items = self.splits["train"], self.splits["val_a"] + self.splits["val_b"]

    def validation(self, model, tf):
        from pawmatch import embed

        emb = embed.encode(model, tf, [p for p, _ in self.val_items])
        dogs = np.array([d for _, d in self.val_items])
        g, q, _ = data.gallery_query(self.val_items, self.p["seed"])
        return {"rank1": float((evaluate._ranks(emb[q], dogs[q], emb[g], dogs[g]) == 1).mean()),
                "map": float(evaluate.leave_one_out_ap(emb, dogs)[1].mean())}

    def run(self, arm, lr, seed, stop):
        """Train one run, or return its record if it already finished."""
        import torch

        from pawmatch import embed, train

        name = f"{arm}_lr{lr:g}_seed{seed}_stop{stop}"
        record, weights, state = (self.dir / f"{name}{ext}" for ext in (".json", ".pt", ".state"))
        if record.exists() and weights.exists():
            return json.loads(record.read_text())
        print(f"== {name}", flush=True)
        model, tf = embed.build(MODEL)
        every = self.s["eval_every"]

        def check(step, m):
            if step % every and step != stop:
                return None
            v = self.validation(m, tf)
            print(f"step {step} validation rank-1 {v['rank1']:.4f} mAP {v['map']:.4f}", flush=True)
            return {"validation": v}

        log = train.fit(model, tf, self.train_items, ARMS[arm], self.s["max_steps"], seed, self.s["precision"],
                        lr_backbone=lr, stop=stop, on_step=check, checkpoint=state,
                        checkpoint_every=self.s["checkpoint_every"])
        self.dir.mkdir(parents=True, exist_ok=True)
        torch.save({"backbone": {k: v.cpu() for k, v in model.state_dict().items()}, "run": name,
                    "terms": data.model_terms(self.cfg)}, weights)
        out = {"arm": arm, "lr_backbone": lr, "seed": seed, "stop": stop, "max_steps": self.s["max_steps"],
               "validation": {str(i + 1): r["validation"] for i, r in enumerate(log) if "validation" in r},
               "arcface_loss": [round(r["arcface"], 4) for r in log],
               "train_seconds": sum(r["seconds"] for r in log), "hardware": evaluate.hardware(),
               "code_commit": evaluate.commit()}
        write(record, out)
        state.unlink(missing_ok=True)
        return out

    def tune(self):
        grid = [self.run(arm, lr, self.s["tune_seed"], self.s["max_steps"]) for lr in self.s["lr_backbone"] for arm in ARMS]
        from pawmatch import embed

        frozen = self.validation(*embed.build(MODEL))
        write(SELECTION, {
            "dataset": "dogfacenet", "split_sha256": self.sha, "chosen_on": "validation only (val_a and val_b together)",
            "rule": "highest validation leave-one-out mAP averaged over both arms; one learning rate and step count for both",
            "chosen": choose(grid), "frozen_validation": frozen,
            "grid": [{k: r[k] for k in ("arm", "lr_backbone", "seed", "max_steps", "validation", "arcface_loss",
                                        "train_seconds", "hardware", "code_commit")} for r in grid]})

    def finals(self):
        if not SELECTION.exists():
            sys.exit("run the tune stage first")
        sel = json.loads(SELECTION.read_text())
        if sel["split_sha256"] != self.sha:
            sys.exit(f"{SELECTION} was made on another split")
        c = sel["chosen"]
        return {arm: [self.run(arm, c["lr_backbone"], seed, c["steps"]) for seed in self.s["final_seeds"]] for arm in ARMS}

    def weights(self, r):
        return self.dir / f"{r['arm']}_lr{r['lr_backbone']:g}_seed{r['seed']}_stop{r['stop']}.pt"

    def test(self):
        from pawmatch import embed

        if RESULT.exists():
            sys.exit(f"{RESULT} exists; the locked test set is opened once (decisions.md)")
        runs, items, far = self.finals(), self.splits["test"], self.s["far"]
        jobs = [("frozen", None)] + [(arm, r) for arm in ARMS for r in runs[arm]]
        units, details = {}, []
        for name, r in jobs:
            model, tf = embed.build(MODEL, self.weights(r) if r else None)
            val = embed.encode(model, tf, [p for p, _ in self.val_items])
            impostors = evaluate.pair_scores(val, np.array([d for _, d in self.val_items]))[2]
            t, _ = metrics.threshold_at_far(impostors, far)
            emb = embed.encode(model, tf, [p for p, _ in items])
            np.savez(self.dir / f"test_{name}_{r['seed'] if r else 0}.npz", emb=emb)
            u, achieved = per_unit(items, emb, t, self.p["seed"], self.p["unknown_frac"])
            units.setdefault(name, []).append(u)
            details.append({"model": name, "seed": r["seed"] if r else None, "threshold": t, "achieved_far": achieved})
        models, tests = summarize(units, self.p["bootstrap"], self.p["seed"])
        n = {k: {"values": len(v[0]), "dogs": len(set(v[1]))} for k, v in units["frozen"][0].items()}
        write(RESULT, {
            "headline": headline(models, tests), "dataset": "dogfacenet", "split": "dogfacenet_v2, locked test",
            "split_sha256": self.sha, "hardware": evaluate.hardware(), "code_commit": evaluate.commit(),
            "settings": json.loads(SELECTION.read_text())["chosen"], "seeds": self.s["final_seeds"], "n": n,
            "tar_at": {"target_far": far, "threshold_from": "impostor pairs of the validation dogs, per model", "runs": details},
            "bootstrap_resamples": self.p["bootstrap"], "models": models,
            "tests": {"test": "two-sided paired sign-flip permutation test on seed-averaged values, dogs as units, 10,000 permutations",
                      "correction": f"Benjamini-Hochberg across all {len(tests)} tests", "results": tests}})
        print(headline(models, tests))

    def errors(self):
        """Wrong rank-1 matches of the arm with the higher validation mAP, first final seed."""
        from PIL import Image, ImageDraw

        sel, items, seed = json.loads(SELECTION.read_text()), self.splits["test"], self.s["final_seeds"][0]
        c = sel["chosen"]
        arm = max(ARMS, key=lambda a: next(r["validation"][str(c["steps"])]["map"] for r in sel["grid"]
                                           if (r["arm"], r["lr_backbone"]) == (a, c["lr_backbone"])))
        cache = self.dir / f"test_{arm}_{seed}.npz"
        if not cache.exists():
            sys.exit("run the test stage first")
        emb, dogs = np.load(cache)["emb"], np.array([d for _, d in items])
        g, q, _ = data.gallery_query(items, self.p["seed"])
        S = emb[q] @ emb[g].T
        best = S.argmax(1)
        wrong = [k for k in range(len(q)) if dogs[g[best[k]]] != dogs[q[k]]]
        picked = sorted(random.Random(0).sample(wrong, min(N_ERRORS, len(wrong))))
        sheet = Image.new("RGB", (4 * 350, math.ceil(len(picked) / 4) * 135), "white")
        draw, rows = ImageDraw.Draw(sheet), []
        for n, k in enumerate(picked):
            true = next(j for j, i in enumerate(g) if dogs[i] == dogs[q[k]])
            x, y = n % 4 * 350, n // 4 * 135
            for side, i in enumerate((q[k], g[best[k]], g[true])):
                with Image.open(items[i][0]) as im:
                    sheet.paste(im.convert("RGB").resize((112, 112)), (x + side * 113, y + 16))
            draw.text((x, y + 2), f"{n + 1}: query | matched {S[k, best[k]]:.2f} | right dog {S[k, true]:.2f}", fill="black")
            rows.append({"n": n + 1, "query": items[q[k]][0], "matched": items[g[best[k]]][0], "right": items[g[true]][0],
                         "matched_score": round(float(S[k, best[k]]), 4), "right_score": round(float(S[k, true]), 4), "cause": ""})
        sheet.save(self.dir / "errors.png")
        out = Path("results/dogfacenet_study_errors.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"{len(wrong)} of {len(q)} queries wrong for {arm}, seed {seed}. Fill in the cause column of {out} "
              f"(lighting, angle, similar dog, crop, other) from {self.dir / 'errors.png'}")

    def estimate(self):
        """Hours for the whole study on this machine, from a few timed steps."""
        import statistics

        from pawmatch import embed, train

        model, tf = embed.build(MODEL)
        log = train.fit(model, tf, self.train_items, 1.0, 40, 0, self.s["precision"], stop=12, log_every=100)
        sec = {ph: statistics.median([r["seconds"] for r in log if r["phase"] == ph][1:]) for ph in ("head", "full")}
        start = time.perf_counter()
        self.validation(model, tf)
        check, steps = time.perf_counter() - start, self.s["max_steps"]
        warm = math.ceil(train.WARMUP_FRAC * steps)
        one = warm * sec["head"] + (steps - warm) * sec["full"] + check * steps // self.s["eval_every"]
        runs = len(ARMS) * (len(self.s["lr_backbone"]) + len(self.s["final_seeds"]))
        print(f"{evaluate.hardware()}: {sec['full']:.2f} s per full step, {check:.0f} s per validation check. "
              f"At most {runs * one / 3600:.1f} hours for {runs} runs of {steps} steps.")


def main(config, stage="all"):
    study = Study(config)
    if stage in ("tune", "final", "test", "all") and evaluate.commit() == "uncommitted changes":
        sys.exit("commit the code first, so the results carry a real commit")
    stages = ("tune", "final", "test", "errors") if stage == "all" else (stage,)
    for s in stages:
        {"tune": study.tune, "final": study.finals, "test": study.test, "errors": study.errors, "estimate": study.estimate}[s]()


if __name__ == "__main__":
    main(*sys.argv[1:])
