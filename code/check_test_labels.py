import glob, os, sys
import xml.etree.ElementTree as ET
from collections import Counter

root = sys.argv[1]
ann_dir = os.path.join(root, "test", "annotation")
gt_dir = os.path.join(root, "test", "ground_truth")

def read_xml(path):
    boxes = []
    for obj in ET.parse(path).getroot().findall("object"):
        name = obj.findtext("name").strip()
        b = obj.find("bndbox")
        coords = tuple(int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((name,) + coords)
    return sorted(boxes)

def read_txt(path):
    boxes = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if p:
                boxes.append((p[0],) + tuple(int(float(x)) for x in p[1:5]))
    return sorted(boxes)

classes, mismatch, missing, total = Counter(), [], [], 0
for xml_path in sorted(glob.glob(os.path.join(ann_dir, "*.xml"))):
    stem = os.path.splitext(os.path.basename(xml_path))[0]
    total += 1
    xml_boxes = read_xml(xml_path)
    classes.update(b[0] for b in xml_boxes)
    txt_path = os.path.join(gt_dir, stem + ".txt")
    if not os.path.exists(txt_path):
        missing.append(stem)
    elif xml_boxes != read_txt(txt_path):
        mismatch.append(stem)

print("images checked:", total)
print("missing ground_truth file:", len(missing))
print("images with box mismatches:", len(mismatch))
print("object counts per class (XML):", dict(classes))
for s in mismatch[:20]:
    print("  mismatch:", s)
