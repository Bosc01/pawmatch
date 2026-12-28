"""The browser demo: its files, its numbers, its notices, and its JavaScript pipeline."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pawmatch import demo, detect

MANIFEST = json.loads(demo.MANIFEST.read_text())


def test_page_numbers_come_from_the_committed_study():
    r = json.loads(demo.STUDY.read_text())
    shown, rank1 = MANIFEST["embedding_model"]["result"], r["models"]["arcface"]["rank1"]
    assert shown == demo.study_run()
    assert shown["rank1"] == rank1["per_seed"][0] and shown["rank1_mean"] == rank1["value"] and r["seeds"][0] == 1
    page = Path("demo/index.html").read_text() + Path("demo/app.js").read_text()
    assert not [n for n in ("93.", "596", "4.7%") if n in page]  # the page reads its numbers from the manifest
    d = MANIFEST["detector"]
    assert (d["threshold"], d["crop_scale"], d["cover"]) == (detect.THRESHOLD, detect.CROP_SCALE, detect.COVER)


def test_parity_result_is_for_the_manifest_in_the_repository():
    r = json.loads(demo.PARITY_OUT.read_text())
    assert r["manifest_sha256"] == demo.describe(demo.MANIFEST)["sha256"], "run make demo-parity"
    assert r["code_commit"] != "uncommitted changes" and "Chrome" in r["browser"]
    assert sum(s["photos"] for s in r["sets"].values()) >= 100
    for s in r["sets"].values():
        assert s["same_top_match"] == s["same_top_match_count"] / s["photos"]


def test_notice_ships_with_the_release_and_separates_the_detector_from_the_mit_license():
    assert MANIFEST["files"]["NOTICE.txt"] == demo.describe(Path("NOTICE")), "run make demo-assets"
    assert {"licenses/apache-2.0.txt", "licenses/torchvision.txt", "licenses/onnxruntime.txt"} <= set(MANIFEST["files"])
    detector = Path("NOTICE").read_text().split("\n1. ")[1].split("\n2. ")[0]
    assert "CC BY-SA 4.0" in detector and "NOT covered by the repository's MIT license" in detector
    assert "may have their own licenses or terms and conditions derived from" in detector
    dogs = json.loads(Path("splits/dogfacenet_v2.json").read_text())["dogs"]
    trained = json.loads(Path("results/detection_oxford_trained.json").read_text())["half_a_split"]["train"]
    assert f"{trained} dog photos" in detector and f"of {len(dogs['train'])} dogs" in Path("NOTICE").read_text()


def test_verify_reports_missing_extra_and_changed_files(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    for name in ("same", "changed", "missing"):
        (root / name).write_text(name)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {p.name: demo.describe(p) for p in root.iterdir()}}))
    assert demo.verify(root, manifest) == []
    (root / "changed").write_text("CHANGED")
    (root / "missing").unlink()
    (root / "extra").write_text("")
    assert sorted(demo.verify(root, manifest)) == ["changed: changed", "missing: missing", "not in the manifest: extra"]


def test_local_assets_match_the_manifest():
    if not demo.ASSETS.exists():
        pytest.skip("demo assets are not built here")
    assert demo.verify() == []


def node(script, *args):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    head = f"import * as p from {json.dumps((Path.cwd() / 'demo/pipeline.js').as_uri())}; import fs from 'node:fs';"
    out = subprocess.run(["node", "--input-type=module", "-e", head + script, *map(str, args)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.parametrize("w,h,box", [(500, 375, (120.3, 40.7, 300.9, 260.2)), (91, 333, (5, 200, 80, 320)), (224, 224, (0, 0, 60, 90)),
                                     (301, 300, (10.5, 10.5, 60.5, 60.5))])
def test_javascript_crop_and_resize_equal_pillow(tmp_path, w, h, box):
    pixels = np.random.default_rng(w).integers(0, 256, (h, w, 3), np.uint8)
    (tmp_path / "in").write_bytes(pixels.tobytes())
    node("""const [dir, w, h, box] = process.argv.slice(1).map((v, i) => (i ? JSON.parse(v) : v));
        const img = {data: new Uint8Array(fs.readFileSync(dir + '/in')), w, h};
        fs.writeFileSync(dir + '/face', p.resize(p.crop(img, ...p.square(box, w, h, 1.2)), 224, 224).data);
        fs.writeFileSync(dir + '/whole', p.resize(img, 224, 224).data);
        console.log('null')""", tmp_path, w, h, json.dumps(box))
    img = Image.fromarray(pixels)
    for name, expected in (("face", detect.align(img, box)), ("whole", img.resize((224, 224), Image.BICUBIC))):
        got = np.frombuffer((tmp_path / name).read_bytes(), np.uint8).reshape(224, 224, 3)
        assert np.array_equal(got, np.asarray(expected)), name


def test_javascript_routes_and_a_drawn_box_never_uses_the_detector():
    r = node("""const cfg = {top_k: 2, detector: {threshold: 0.2, crop_scale: 1.2, cover: 0.5}, embedding_model: {mean: [0, 0, 0], std: [1, 1, 1]}};
        const img = {data: new Uint8Array(100 * 80 * 3), w: 100, h: 80}, out = {}, gallery = new Float32Array([1, 0, 0, 1, 0.6, 0.8]);
        const found = {none: [[], []], low: [[20, 10, 60, 40], [0.1]], best: [[0, 0, 5, 5, 20, 10, 60, 40], [0.3, 0.9]], large: [[0, 0, 90, 70], [0.9]]};
        for (const [name, [boxes, scores]] of Object.entries(found)) {
          const m = await p.match(img, null, cfg, gallery, async (model) => model === 'detector' ? {boxes, scores} : {embedding: [0, 1]});
          out[name] = [m.route, m.box, m.matches.map((x) => x.index)];
        }
        const used = [];
        const m = await p.match(img, [20, 10, 60, 40], cfg, gallery, async (model) => { used.push(model); return {embedding: [0, 1]}; });
        out.drawn = [m.route, m.area, used];
        console.log(JSON.stringify(out))""")
    assert r["none"] == ["whole_photo_no_box", None, [1, 2]] and r["low"][:2] == ["whole_photo_no_box", None]
    assert r["best"][:2] == ["face_box", [20, 10, 60, 40]] and r["large"][0] == "whole_photo_box_covers_most"
    assert r["drawn"] == ["drawn_box", [16, 1, 64, 49], ["embedding"]]


def test_the_page_shows_the_committed_scores_on_photos_that_look_different():
    text = re.search(r'<p id="harder">(.*?)</p>', Path("demo/index.html").read_text(), re.S)[1]
    groups = json.loads(Path("results/photo_likeness.json").read_text())["groups"]
    shown = [("fifth_1", "arcface"), ("all", "frozen"), ("fifth_1", "frozen")]
    assert re.findall(r"[\d.]+%", text) == [f"{100 * groups[g]['rank1'][m]['value']:.2f}%" for g, m in shown]
