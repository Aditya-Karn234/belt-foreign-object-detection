import sys
from pathlib import Path
from PIL import Image
import imagehash

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
SITES = {
    "WANGJIALING": {
        "root": BASE / "WANGJIALING/object_detection",
        "prefix": "WANGJIALING_objdet_CGUF",
        "ranges": {"train": (1, 720), "val": (721, 960), "test": (961, 1200)},
        "boundaries": [720, 960],
        "controls": [360, 840, 1080],
    },
    "GUOBEI": {
        "root": BASE / "DsCGF-1/object_detection/productive_state",
        "prefix": "GUOBEI_objdet_CGUF",
        "ranges": {"train": (1, 8350), "val": (8351, 11928), "test": (11929, 12828)},
        "boundaries": [8350, 11928],
        "controls": [4000, 10000, 12500],
    },
}

def find(site, idx):
    for split, (lo, hi) in site["ranges"].items():
        if lo <= idx <= hi:
            hits = list((site["root"] / split / "img").glob(f"{site['prefix']}_{idx:07d}.*"))
            if len(hits) != 1:
                sys.exit(f"expected one image for frame {idx} in {split}, found {len(hits)}")
            return hits[0]
    sys.exit(f"frame {idx} is outside every split")

def dist(site, a, b):
    ha = imagehash.phash(Image.open(find(site, a)))
    hb = imagehash.phash(Image.open(find(site, b)))
    return ha - hb  # Hamming distance: 0 = identical, small = near-duplicate

for name, site in SITES.items():
    print(f"== {name} ==")
    for b in site["boundaries"]:
        print(f"boundary {b}|{b+1} and neighbours moving away from it:")
        for k in range(0, 6):
            print(f"  {b-k}|{b+1+k}: {dist(site, b-k, b+1+k)}")
    for c in site["controls"]:
        print(f"control {c}|{c+1}: {dist(site, c, c+1)}")
