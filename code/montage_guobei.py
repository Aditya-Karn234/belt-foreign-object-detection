import sys
from pathlib import Path
from PIL import Image

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
root = BASE / "DsCGF-1/object_detection/productive_state"
ranges = {"train": (1, 8350), "val": (8351, 11928), "test": (11929, 12828)}

def find(idx):
    for split, (lo, hi) in ranges.items():
        if lo <= idx <= hi:
            hits = list((root / split / "img").glob(f"*_{idx:07d}.jpg"))
            if len(hits) != 1:
                sys.exit(f"frame {idx}: {len(hits)} images")
            return hits[0]
    sys.exit(f"frame {idx} outside all splits")

for a, b in [(8350, 8351), (11928, 11929), (2000, 2121)]:
    imgs = [Image.open(find(i)).convert("RGB") for i in (a, b)]
    imgs = [im.resize((640, int(im.height * 640 / im.width))) for im in imgs]
    out = Image.new("RGB", (1290, max(im.height for im in imgs)), "white")
    out.paste(imgs[0], (0, 0))
    out.paste(imgs[1], (650, 0))
    path = BASE / f"results/guobei_montage_{a}_{b}.jpg"
    out.save(path, quality=90)
    print(path)
