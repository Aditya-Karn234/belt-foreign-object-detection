"""Frozen embeddings of the mined crops (docs/DECISIONS.md 2026-11-24 "Embedding model plan").

    env311/bin/python code/embed_crops.py --tag det1280 --site guobei      (PBS GPU job, after code/gpu_pick.sh)

Reads runs/crop_mining/<tag>/<site>_dets.csv (code/mine_crops.py). For each detection with conf >= --min-conf: the box
is clipped to the image, 10% margin added on each side, cropped from the frame, long side capped at 512 (LANCZOS, as
make_crops.py), then letterboxed to 224 x 224 (aspect kept, bicubic, centred, padded with the ImageNet mean colour).
Crops go straight from the decoded frame to the model, with no JPEG round trip, as they would at inference.
All three backbones use ImageNet mean/std and bicubic interpolation (asserted from each model's timm configuration).
float32, no autocast. Each embedding is the model's default pooled output, L2-normalised.

Writes runs/embeddings/<tag>/<site>__<model>.npy (float32, N x d, same order as <site>_rows.npy, the row numbers of
the dets CSV) and <site>_summary.json (hardware, versions, backbone SHA-256, times, peak memory).
"""
import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
MARGIN, MAX_SIDE, SIZE = 0.10, 512, 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PAD = tuple(int(round(255 * m)) for m in MEAN)
MODELS = {"vit_small_patch14_dinov2.lvd142m": dict(img_size=SIZE), "resnet50.a1_in1k": {}, "convnext_tiny.fb_in1k": {}}


def cut(im, box):
    """im: RGB PIL image. box: x0, y0, x1, y1. Returns a SIZE x SIZE PIL image."""
    from PIL import Image
    W, H = im.size
    x0, y0, x1, y1 = max(0.0, box[0]), max(0.0, box[1]), min(float(W), box[2]), min(float(H), box[3])
    bw, bh = x1 - x0, y1 - y0
    c = im.crop((int(max(0, round(x0 - MARGIN * bw))), int(max(0, round(y0 - MARGIN * bh))),
                 int(min(W, round(x1 + MARGIN * bw))), int(min(H, round(y1 + MARGIN * bh)))))
    s = MAX_SIDE / max(c.size)
    if s < 1:
        c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.Resampling.LANCZOS)
    s = SIZE / max(c.size)
    c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.Resampling.BICUBIC)
    out = Image.new("RGB", (SIZE, SIZE), PAD)
    out.paste(c, ((SIZE - c.width) // 2, (SIZE - c.height) // 2))
    return out


class Frames:
    """Dataset: one item per frame -> (row numbers, uint8 crops N x 3 x SIZE x SIZE)."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        img, rows, boxes = self.items[i]
        with Image.open(BASE / img) as im:
            im = im.convert("RGB")
        crops = np.stack([np.asarray(cut(im, b)) for b in boxes]).transpose(0, 3, 1, 2)
        return np.array(rows), np.ascontiguousarray(crops)


def load_model(name):
    import timm
    f = BASE / "weights/backbones" / name / "model.safetensors"
    net = timm.create_model(name, pretrained=True, num_classes=0, pretrained_cfg_overlay=dict(file=str(f)), **MODELS[name])
    c = net.pretrained_cfg
    assert tuple(c["mean"]) == MEAN and tuple(c["std"]) == STD and c["interpolation"] == "bicubic", c
    return net.eval()


def embed_batch(net, x):
    """x: uint8 tensor on the model's device."""
    import torch
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1); s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return torch.nn.functional.normalize(net((x.float() / 255 - m) / s), dim=1)


def main():
    import timm
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--min-conf", type=float, default=0.001)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--cpu-smoke", type=int, default=0, help="first N frames on CPU, to --out-dir (no GPU job needed)")
    ap.add_argument("--cpu", action="store_true", help="run on CPU (PBS workq job)")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th frame starting at i; --merge joins the shards")
    ap.add_argument("--merge", type=int, default=0, help="join N shards into the final files and exit")
    ap.add_argument("--mine-dir"); ap.add_argument("--out-dir")
    a = ap.parse_args()
    if not (a.cpu_smoke or a.cpu or a.merge) and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("CUDA_VISIBLE_DEVICES not set: source code/gpu_pick.sh first")
    dev = "cpu" if a.cpu_smoke or a.cpu else "cuda"
    si, sn = (int(v) for v in a.shard.split("/"))
    sfx = "" if sn == 1 else "__shard%d" % si
    out = Path(a.out_dir) if a.out_dir else BASE / "runs/embeddings" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    mine = Path(a.mine_dir) if a.mine_dir else BASE / "runs/crop_mining" / a.tag
    if a.merge:
        for n in a.models.split(","):
            R = [np.load(out / ("%s_rows__shard%d__%s.npy" % (a.site, i, n))) for i in range(a.merge)]
            E = [np.load(out / ("%s__%s__shard%d.npy" % (a.site, n, i))) for i in range(a.merge)]
            r, e = np.concatenate(R), np.concatenate(E)
            o = np.argsort(r); r, e = r[o], e[o]
            want = np.array([i for i, d in enumerate(csv.DictReader(open(mine / (a.site + "_dets.csv")))) if float(d["conf"]) >= a.min_conf])
            assert (r == want).all() and np.isfinite(e).all()
            rp = out / (a.site + "_rows.npy")
            assert not rp.exists() or (np.load(rp) == r).all()
            np.save(rp, r); np.save(out / ("%s__%s.npy" % (a.site, n)), e)
            print("merged", a.site, n, e.shape)
        return
    per = {}
    for i, r in enumerate(csv.DictReader(open(mine / (a.site + "_dets.csv")))):
        if float(r["conf"]) >= a.min_conf:
            p = per.setdefault(r["img"], ([], []))
            p[0].append(i); p[1].append([float(r[c]) for c in ("x0", "y0", "x1", "y1")])
    items = [(img, rows, boxes) for img, (rows, boxes) in per.items()]
    if a.cpu_smoke:
        items = items[:a.cpu_smoke]
    items = items[si::sn]
    order = np.concatenate([np.array(rows) for _, rows, _ in items])
    pos = {int(r): i for i, r in enumerate(order)}
    assert len(pos) == len(order)
    names = a.models.split(",")
    nets = {n: load_model(n).to(dev) for n in names}
    emb = {n: np.full((len(order), nets[n].num_features), np.nan, np.float32) for n in names}
    secs = dict.fromkeys(names, 0.0)
    workers = 0 if dev == "cpu" else max(1, int(os.environ.get("NCPUS", "4")) - 2)
    dl = torch.utils.data.DataLoader(Frames(items), batch_size=None, num_workers=workers)
    t0 = time.time()
    buf_r, buf_x, nbuf = [], [], 0

    def flush():
        nonlocal buf_r, buf_x, nbuf
        rows = np.concatenate(buf_r); xs = torch.cat(buf_x)
        idx = np.array([pos[int(r)] for r in rows])
        for s in range(0, len(rows), a.batch):
            x = xs[s:s + a.batch].to(dev)
            for n in names:
                t = time.time()
                emb[n][idx[s:s + a.batch]] = embed_batch(nets[n], x).cpu().numpy()
                secs[n] += time.time() - t
        buf_r, buf_x, nbuf = [], [], 0

    with torch.inference_mode():
        for k, (rows, crops) in enumerate(dl):
            buf_r.append(np.asarray(rows)); buf_x.append(torch.as_tensor(crops)); nbuf += len(rows)
            if nbuf >= a.batch:
                flush()
            if k % 500 == 0:
                print("frame %d/%d  %.0f s" % (k, len(items), time.time() - t0), flush=True)
        if nbuf:
            flush()
    if sn == 1:
        np.save(out / (a.site + "_rows.npy"), order)
    for n in names:
        assert np.isfinite(emb[n]).all() and np.allclose(np.linalg.norm(emb[n], axis=1), 1, atol=1e-3)
        np.save(out / ("%s__%s%s.npy" % (a.site, n, sfx)), emb[n])
        if sn > 1:
            np.save(out / ("%s_rows%s__%s.npy" % (a.site, sfx, n)), order)
    lock = {r["model"]: r["sha256"] for r in csv.DictReader(open(BASE / "results/backbone_lock.csv")) if r["file"] == "model.safetensors"}
    summ = dict(site=a.site, tag=a.tag, min_conf=a.min_conf, crops=len(order), frames=len(items), total_s=round(time.time() - t0, 1),
                embed_s_per_model={n: round(v, 1) for n, v in secs.items()}, batch=a.batch, workers=workers, host=platform.node(),
                pbs_job=os.environ.get("PBS_JOBID"), gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None,
                peak_alloc_mb=round(torch.cuda.max_memory_allocated() / 1048576) if dev == "cuda" else None,
                versions=dict(python=platform.python_version(), torch=torch.__version__, timm=timm.__version__),
                backbone_sha256={n: lock[n] for n in names}, crop=dict(margin=MARGIN, max_side=MAX_SIDE, size=SIZE, pad=PAD))
    (out / ("%s_summary%s%s.json" % (a.site, sfx, "" if sn == 1 else "__" + "+".join(names)))).write_text(json.dumps(summ, indent=1))
    print("SUMMARY", json.dumps(summ))


if __name__ == "__main__":
    main()
