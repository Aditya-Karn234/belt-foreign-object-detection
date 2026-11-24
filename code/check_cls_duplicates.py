"""Check the released image_classification crops (productive state) for byte-identical files
within and across splits. Motivation: Guobei val and test have identical counts in every class
(docs/DATASET.md, 2026-11-24). Reports overlaps per class and across classes, for both sites.
Read-only. Runs in env (Python 3.6).
"""
import hashlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
ROOTS = {
    "guobei": BASE / "DsCGF-1/image_classification/productive_state",
    "wangjialing": BASE / "WANGJIALING/image_classification",
}


def md5(p):
    h = hashlib.md5()
    with open(str(p), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


for site, root in ROOTS.items():
    print("==", site, root)
    by_hash = defaultdict(list)          # hash -> [(split, class, name)]
    n = 0
    for split in ("train", "val", "test"):
        for cdir in sorted((root / split).iterdir()):
            for f in sorted(cdir.iterdir()):
                by_hash[md5(f)].append((split, cdir.name, f.name))
                n += 1
    print("files hashed:", n, "distinct contents:", len(by_hash))

    within = defaultdict(int)            # (split) -> extra copies inside one split
    across = defaultdict(int)            # (splitA, splitB) -> hashes present in both
    label_conflict = 0                   # same content, different class
    examples = defaultdict(list)
    for h, locs in by_hash.items():
        splits = sorted({s for s, _, _ in locs})
        for s in splits:
            k = sum(1 for x in locs if x[0] == s)
            if k > 1:
                within[s] += k - 1
        for a, b in combinations(splits, 2):
            across[(a, b)] += 1
            if len(examples[(a, b)]) < 5:
                examples[(a, b)].append(locs)
        if len({c for _, c, _ in locs}) > 1:
            label_conflict += 1
    for s in ("train", "val", "test"):
        print("  duplicate copies within", s, ":", within[s])
    for pair in (("test", "train"), ("test", "val"), ("train", "val")):
        print("  contents shared by", pair[0], "and", pair[1], ":", across[pair])
        for ex in examples[pair]:
            print("     e.g.", ex)
    print("  contents appearing under more than one class:", label_conflict)

    # Per-class val/test overlap, the specific concern for Guobei.
    for cls in sorted({c for locs in by_hash.values() for _, c, _ in locs}):
        v = {h for h, locs in by_hash.items() if ("val", cls) in {(s, c) for s, c, _ in locs}}
        t = {h for h, locs in by_hash.items() if ("test", cls) in {(s, c) for s, c, _ in locs}}
        print("  class %-15s val %6d test %6d shared %6d" % (cls, len(v), len(t), len(v & t)))
print("done")
