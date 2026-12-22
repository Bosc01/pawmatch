"""List DogFaceNet dogs that may be filed under two ids.

Two ids are a candidate when one photo of each is close to a shifted or zoomed crop of
the other: the best correlation between 24 x 24 colour thumbnails over 27 crops. The
list is ranked and only suggests pairs. A person decides, and confirmed pairs go in
splits/dogfacenet_aliases.json. Dark dogs on plain backgrounds score high without
being the same dog, so the score alone is not enough.

Usage: python scripts/find_duplicate_dogs.py [IMAGES_DIR]    (about 3 minutes on 2 CPU cores)
Writes data/cache/duplicate_dogs.png, a contact sheet of the top pairs.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SHOWN, COLUMNS, THUMB = 48, 8, 96
CROPS = [(24 + dx - s, 24 + dy - s, 200 + dx + s, 200 + dy + s)
         for s in (-10, 0, 10) for dx in (-14, 0, 14) for dy in (-14, 0, 14)]


def thumb(im, box):
    v = np.asarray(im.crop(box).resize((24, 24), Image.BILINEAR), np.float32).reshape(-1, 3)
    v = (v - v.mean(0)).ravel()
    return v / (np.linalg.norm(v) + 1e-6)


def main(images="data/dogfacenet/after_4_bis"):
    paths = sorted(str(p) for p in Path(images).rglob("*.jpg"))
    dogs = np.array([Path(p).parent.name for p in paths])
    base, crops = [], []
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
        base.append(thumb(im, (24, 24, 200, 200)))
        crops.append([thumb(im, b) for b in CROPS])
    base, crops = np.array(base), np.array(crops)
    best = np.full((len(paths), len(paths)), -1, np.float32)
    for k in range(len(CROPS)):
        np.maximum(best, base @ crops[:, k].T, out=best)
    best = np.maximum(best, best.T)
    best[dogs[:, None] == dogs[None]] = -1
    a, b = np.triu_indices(len(paths), 1)
    pairs = {}
    for k in np.argsort(-best[a, b])[:4000]:
        i, j = a[k], b[k]
        pairs.setdefault(tuple(sorted((str(dogs[i]), str(dogs[j])), key=int)), (float(best[i, j]), i, j))
    top = sorted(pairs.items(), key=lambda x: -x[1][0])[:SHOWN]
    sheet = Image.new("RGB", (COLUMNS * 200, -(-len(top) // COLUMNS) * 112), "white")
    draw = ImageDraw.Draw(sheet)
    for n, ((d, e), (score, i, j)) in enumerate(top):
        x, y = n % COLUMNS * 200, n // COLUMNS * 112
        for side, p in enumerate((paths[i], paths[j])):
            with Image.open(p) as im:
                sheet.paste(im.convert("RGB").resize((THUMB, THUMB)), (x + side * 97, y + 14))
        draw.text((x, y + 1), f"{d}/{e} {score:.2f}", fill="black")
        print(f"{d}\t{e}\t{score:.3f}\t{paths[i]}\t{paths[j]}")
    out = Path("data/cache/duplicate_dogs.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
