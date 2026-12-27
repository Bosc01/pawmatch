"""README tables and resume-bullet facts, built only from results/*.json.

results/dev/ holds DogFaceNet development runs and is never read here. The glob
below is not recursive, and tests/test_report.py fails if that changes.

Usage: python -m pawmatch.report readme|facts
"""
import json
import re
import sys
from pathlib import Path


def load_results(root="results"):
    return {p.name: json.loads(p.read_text()) for p in sorted(Path(root).glob("*.json"))}


def _pct(m):
    lo, hi = m["ci95"]
    return f"{100 * m['value']:.2f}% ({100 * lo:.2f} to {100 * hi:.2f})"


def m1_table(results):
    rows = [r for r in results.values() if "closed_set" in r]
    if not rows:
        return "No PetFace results yet."
    lines = ["| Model | Rank-1 | Rank-5 | mAP | Verification AUC (paper method) |", "|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {_pct(r['closed_set']['rank1'])} | {_pct(r['closed_set']['rank5'])} | "
              f"{_pct(r['map_leave_one_out'])} | {_pct(r['verification']['auc_clamped_as_paper'])} |" for r in rows]
    return "\n".join(lines)


def m4_table(results):
    r = results.get("m4_latency.json")
    if not r:
        return "No C++ benchmark yet."
    rows = ", ".join(f"{int(size):,} rows: {g['real']:,} real and {g['synthetic']:,} synthetic"
                     for size, g in r["gallery_rows"].items())
    lines = [f"{r['hardware']}, {r['threads']} thread, top {r['k']}, one query at a time. Each figure is the median "
             f"across {r['rounds']} rounds of that round's percentile over {r['timed_queries']:,} queries. "
             f"Gallery {rows}; synthetic rows are random unit vectors, and brute-force latency does not "
             f"depend on vector values. Real rows are {r['vectors']['source']}.", "",
             "| Gallery | Version | p50 (us) | p99 (us) | p99.9 (us) | Heap allocations per query |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {s['gallery']:,} | {s['version']} | {s['p50_us']:.1f} | {s['p99_us']:.1f} | {s['p999_us']:.1f} | "
              f"{s['heap_allocations_per_query']:g} |" for s in r["summary"]]
    return "\n".join(lines)


def detector_table(results):
    trained, quant = results.get("detection_oxford_trained.json"), results.get("quantization.json")
    if not (trained and quant):
        return "No detector results yet."
    half_b, recall, latency = trained["half_b_result"], quant["recall"]["half_b"], quant["latency"]
    return "\n".join([
        f"Dog-head detection on {recall['n']:,} held-out Oxford-IIIT Pet photos, recall at IoU 0.5 with 95% bootstrap "
        f"intervals. Latency is p50 at batch 1 on the CPU ({quant['hardware']}), measured only for the trained detector.", "",
        "| Detector | Recall at IoU 0.5 | Size (MB) | p50 latency (ms) |", "|---|---|---|---|",
        f"| OWL-ViT, zero-shot baseline | {_pct(half_b['baseline_owlvit_half_b'])} | | |",
        f"| Faster R-CNN, trained here | {_pct(half_b['recall_at_iou50'])} | {quant['size_mb']['fp32']:.1f} | "
        f"{latency['fp32']['p50_ms']:.1f} |",
        f"| Faster R-CNN, int8 | {_pct(recall['int8']['recall_at_iou50'])} | {quant['size_mb']['int8']:.1f} | "
        f"{latency['int8']['p50_ms']:.1f} |"])


STUDY_MODELS = {"frozen": "Frozen DINOv2 ViT-S/14", "arcface": "ArcFace fine-tune",
                "arcface_bh": "ArcFace + batch-hard mining"}


def study_table(results):
    r = results.get("dogfacenet_study.json")
    if not r:
        return "Not run yet. The protocol is fixed in `decisions.md` and `configs/dogfacenet_train.toml`."

    def cell(m):
        return _pct(m) + (f", seed SD {100 * m['seed_std']:.2f}" if "seed_std" in m else "")

    c, n = r["settings"], r["n"]["rank1"]
    lines = [r["headline"], "",
             f"{n['values']:,} queries over {n['dogs']} dogs, none seen in training or validation. Fine-tuned rows are the "
             f"mean of {len(r['seeds'])} seeds, with 95% bootstrap intervals over dogs. Both fine-tunes use {c['steps']} "
             f"steps and backbone learning rate {c['lr_backbone']:g}, chosen on validation. {r['hardware']}.", "",
             f"| Model | Rank-1 | Rank-5 | mAP | Open-set rank-1 | TAR at {100 * r['tar_at']['target_far']:g}% target FAR |",
             "|---|---|---|---|---|---|"]
    keys = ("rank1", "rank5", "map_leave_one_out", "open_set_rank1", "tar")
    lines += [f"| {STUDY_MODELS[m]} | " + " | ".join(cell(v[k]) for k in keys) + " |" for m, v in r["models"].items()]
    return "\n".join(lines)


def likeness_table(results):
    r = results.get("photo_likeness.json")
    if not r:
        return "Not run yet. The protocol is fixed in `decisions.md`."
    groups = r["groups"]
    names = {"fifth_1": "Least alike fifth", "fifth_2": "Second fifth", "fifth_3": "Middle fifth", "fifth_4": "Fourth fifth",
             "fifth_5": "Most alike fifth", "without_look_alikes": "All, without look-alikes", "all": "All (published above)"}
    gain = {t["group"]: t for t in r["tests"]["results"] if t["a"] == "arcface"}
    lines = ["| Query and gallery photo | Queries | Frozen rank-1 | ArcFace rank-1 | Gain (points) |", "|---|---|---|---|---|"]
    for k, name in names.items():
        v, scores = groups[k]["rank1"], groups[k]["queries"]
        diff = 100 * (v["arcface"]["value"] - v["frozen"]["value"])
        note = "" if k == "all" or gain[k]["significant_at_0.05"] else ", not significant"
        lines.append(f"| {name} | {scores:,} | {_pct(v['frozen'])} | {_pct(v['arcface'])} | {diff:.1f}{note} |")
    return "\n".join(lines)


CUDA_VERSIONS = {"v0_naive": "CPU scalar", "v5_ilp": "CPU AVX2", "cuda_with_transfer": "CUDA, with transfers",
                 "cuda_kernel_only": "CUDA, kernel only"}


def cuda_table(results):
    r = results.get("cuda.json")
    if not r:
        return "No CUDA benchmark yet."
    exact = r["exactness"]
    differ = " and ".join(f"{n} of {exact['queries']:,} queries at {int(size):,} rows"
                          for size, n in exact["queries_that_differ"].items())
    rows = ", ".join(f"{int(size):,} rows: {g['real']:,} real and {g['synthetic']:,} synthetic"
                     for size, g in r["gallery_rows"].items())
    lines = [f"{r['gpu']}, against one thread of a {r['cpu']}, top {r['k']}, one query at a time. Each figure is the "
             f"median across {r['runs']} runs of that run's percentile over {r['timed_queries']:,} queries. Gallery "
             f"{rows}. The CUDA top {r['k']} differs from the AVX2 version, compared bit for bit, on {differ}. The CPU "
             f"is shared, so its timings do not compare with the Apple M5 table above.", "",
             "| Gallery | Version | p50 (us) | p99 (us) |", "|---|---|---|---|"]
    lines += [f"| {s['gallery']:,} | {CUDA_VERSIONS[s['version']]} | {s['p50_us']:,.1f} | {s['p99_us']:,.1f} |"
              for s in r["summary"]]
    return "\n".join(lines)


def problem(results):
    e = results.get("external.json")
    if not e:
        return "Problem statement pending sourced figures."
    intake, rto, chip = e["shelter_intakes_2025"], e["returned_to_owner_2025"], e["microchip_return_to_owner_dogs"]
    return (f"US shelters and rescues took in an estimated {intake['as_published']} dogs and cats in 2025 and returned "
            f"{rto['as_published']} of them to their owners (Shelter Animals Count, 2025 Annual Data Report). In a "
            f"2009 study of 53 shelters, microchipped stray dogs went home {100 * chip['microchipped_stray_dogs']:.1f}% "
            f"of the time, against {100 * chip['all_stray_dogs']:.1f}% for all stray dogs (Lord et al., J Am Vet "
            f"Med Assoc 2009). Sources and caveats are in `results/external.json`.")


def demo_parity(results):
    r = results.get("demo_parity.json")
    if not r:
        return "No parity run yet."
    sets, chrome = r["sets"], r["browser"].split("Chrome/")[1].split(".")[0]
    same = lambda k: f"{sets[k]['same_top_match_count']} of {sets[k]['photos']}"
    return (f"Checked against the Python pipeline on validation photos, in Chrome {chrome}: the browser gives the same top "
            f"match on {same('dogfacenet')} DogFaceNet photos, {same('oxford')} full-size Oxford photos, and "
            f"{same('large_sideways')} large sideways photos. The lowest cosine similarity between the two embeddings of a "
            f"photo is {min(s['cosine_min'] for s in sets.values()):.4f}. Every figure is in `results/demo_parity.json`.")


SECTIONS = {"demo": demo_parity, "problem": problem, "m1": m1_table, "detector": detector_table, "m4": m4_table, "cuda": cuda_table, "study": study_table,
            "likeness": likeness_table}
EXTERNAL = "external.json"  # sourced outside figures: shown in the README, never offered as project results


def readme(path="README.md", root="results"):
    text, results = Path(path).read_text(), load_results(root)
    for name, table in SECTIONS.items():
        text = re.sub(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)",
                      lambda m: m[1] + table(results) + "\n" + m[2], text, flags=re.S)
    Path(path).write_text(text)


def facts(root="results"):
    """Every number available to resume bullets, with the file it comes from."""
    def walk(x, key):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from walk(v, f"{key}.{k}" if key else k)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                yield from walk(v, f"{key}[{i}]")
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            yield key, x
    # vecstore's brute-force speed comes from Apple Accelerate under NumPy, not from vecstore (README).
    return [f"{name}: {k} = {v}" for name, r in load_results(root).items() if name != EXTERNAL
            for k, v in walk(r, "") if "vecstore" not in k]


if __name__ == "__main__":
    if sys.argv[1] == "readme":
        readme()
    else:
        print("\n".join(facts()) or "No results yet.")
