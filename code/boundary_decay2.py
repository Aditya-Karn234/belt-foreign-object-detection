import sys
from functools import lru_cache
from pathlib import Path
from statistics import median
from PIL import Image
import imagehash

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

@lru_cache(None)
def h(idx):
    return imagehash.phash(Image.open(find(idx)))

b = 720
print("k | across 720\\|721 | same-gap train median (i, i+gap)")
for k in [0, 10, 20, 40, 60, 80, 120, 160, 200]:
    across = h(b - k) - h(b + 1 + k)
    gap = 2 * k + 1
    base = median(h(i) - h(i + gap) for i in (50, 100, 150, 200))
    print(f"{k:>3} | {across:>3} | {base:>4}")
