import sys
from pathlib import Path
from PIL import Image

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
root = BASE / "WANGJIALING/object_detection"
prefix = "WANGJIALING_objdet_CGUF"
ranges = {"train": (1, 720), "val": (721, 960), "test": (961, 1200)}

def find(idx):
    for split, (lo, hi) in ranges.items():
        if lo <= idx <= hi:
            hits = list((root / split / "img").glob(f"{prefix}_{idx:07d}.*"))
            if len(hits) != 1:
                sys.exit(f"frame {idx}: {len(hits)} images")
            return hits[0]
    sys.exit(f"frame {idx} outside all splits")

for a, b in [(720, 721), (700, 741), (660, 781)]:
    imgs = [Image.open(find(i)).convert("RGB") for i in (a, b)]
    imgs = [im.resize((640, int(im.height * 640 / im.width))) for im in imgs]
    out = Image.new("RGB", (1280 + 10, max(im.height for im in imgs)), "white")
    out.paste(imgs[0], (0, 0))
    out.paste(imgs[1], (650, 0))
    out.save(BASE / f"results/montage_{a}_{b}.jpg", quality=90)
    print(f"saved results/montage_{a}_{b}.jpg")
