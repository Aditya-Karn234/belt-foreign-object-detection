import sys
from pathlib import Path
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

def h(idx):
    return imagehash.phash(Image.open(find(idx)))

b = 720
for k in range(0, 21, 2):
    print(f"{b-k}|{b+1+k}: {h(b-k) - h(b+1+k)}")
