import sys
from functools import lru_cache
from pathlib import Path
from statistics import median
from PIL import Image
import imagehash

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

@lru_cache(None)
def h(idx):
    return imagehash.phash(Image.open(find(idx)))

OFFSETS = [0, 10, 20, 40, 60, 80, 120, 160, 200]
boundaries = [
    ("train|val", 8350, [2000, 4000, 6000, 7500]),
    ("val|test", 11928, [9000, 9500, 10000, 10500]),
]
for name, b, base_starts in boundaries:
    print(f"== boundary {name} (frames {b}|{b+1})")
    print("k | across | same-gap median")
    for k in OFFSETS:
        across = h(b - k) - h(b + 1 + k)
        gap = 2 * k + 1
        base = median(h(i) - h(i + gap) for i in base_starts)
        print(f"{k:>3} | {across:>3} | {base:>4}")
