import csv, collections, sys
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
xml_index = {}
counts = collections.Counter()
with open(BASE / "results/split_manifest.csv") as fh:
    for row in csv.DictReader(fh):
        if row["status"] != "kept":
            continue
        img = BASE / row["path"]
        split_dir = img.parents[1]
        if split_dir not in xml_index:
            xml_index[split_dir] = {p.stem: p for p in split_dir.rglob("*.xml")}
        xml = xml_index[split_dir].get(img.stem)
        if xml is None:
            sys.exit(f"no xml for {img}")
        counts[(row["site"], row["split"], "frames")] += 1
        for obj in ET.parse(xml).getroot().iter("object"):
            counts[(row["site"], row["split"], obj.findtext("name"))] += 1
for k in sorted(counts):
    print(k, counts[k])
