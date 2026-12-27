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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pawmatch.likeness import likeness, thumbs  # noqa: E402

SHOWN, COLUMNS, THUMB = 48, 8, 96


def main(images="data/dogfacenet/after_4_bis"):
    paths = sorted(str(p) for p in Path(images).rglob("*.jpg"))
    dogs = np.array([Path(p).parent.name for p in paths])
    best = likeness(*thumbs(paths))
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
