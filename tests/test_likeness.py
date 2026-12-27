import json

import numpy as np
import pytest
from PIL import Image

from pawmatch import likeness, study


def test_the_same_photo_shifted_looks_alike_and_another_does_not(tmp_path):
    rng = np.random.default_rng(0)
    a, b = (Image.fromarray(rng.integers(0, 255, (16, 16, 3), np.uint8)).resize((260, 260), Image.BICUBIC) for _ in range(2))
    for name, im in {"a": a.crop((0, 0, 224, 224)), "shifted": a.crop((14, 0, 238, 224)), "b": b.crop((0, 0, 224, 224))}.items():
        im.save(tmp_path / f"{name}.png")
    s = likeness.likeness(*likeness.thumbs([tmp_path / f"{n}.png" for n in ("a", "shifted", "b")]))
    assert s[0, 1] > 0.99 and s[0, 2] < 0.5 and s[0, 1] == s[1, 0]


def test_fifths_are_equal_parts_from_least_to_most_alike():
    part = likeness.fifths(np.array([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 1.0]))
    assert part.tolist() == [4, 0, 2, 1, 3, 0, 3, 1, 2, 4]


def test_breakdown_separates_easy_from_hard_queries():
    alike, dogs = np.linspace(0, 1, 100), np.repeat(np.arange(20), 5)
    right = {"frozen": (alike > 0.5).astype(float), "arcface": np.ones(100), "arcface_bh": np.ones(100)}
    groups, tests = likeness.breakdown(right, alike, 0.8, dogs, 50, 0)
    assert groups["fifth_1"]["rank1"]["frozen"]["value"] == 0 and groups["fifth_5"]["rank1"]["frozen"]["value"] == 1
    assert groups["without_look_alikes"]["queries"] == 80 and len(tests) == 12
    gain = next(t for t in tests if (t["group"], t["a"]) == ("fifth_1", "arcface"))
    assert gain["difference"] == 1 and groups["all"]["rank1"]["frozen"]["value"] == 0.5


def test_the_result_adds_up_to_the_published_study():
    if not likeness.OUT.exists():
        pytest.skip("not run yet")
    r, published = json.loads(likeness.OUT.read_text()), json.loads(study.RESULT.read_text())
    parts = [r["groups"][f"fifth_{k}"] for k in range(1, 6)]
    assert r["split_sha256"] == published["split_sha256"] and "uncommitted" not in r["code_commit"]
    assert sum(p["queries"] for p in parts) == r["groups"]["all"]["queries"] == published["n"]["rank1"]["values"]
    for m, v in published["models"].items():
        total = sum(p["rank1"][m]["value"] * p["queries"] for p in parts) / r["groups"]["all"]["queries"]
        assert total == pytest.approx(v["rank1"]["value"])
