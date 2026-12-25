#!/usr/bin/env python3
"""Turn the samples of build_dataset.py into a tiled YOLO dataset.

  1. merge boxes that overlap or nearly touch
  2. split train/val/test by place, so no site appears in two splits
  3. cut every image into overlapping tiles

Usage:
    uv run prepare_yolo.py --data data/THRAWS
    uv run prepare_yolo.py --data ... --exclude wrong.txt

`--exclude` is a text file with one image name per line (e.g. Fuego_NE_00_2) for
images whose labels you judged wrong: they are left out of every split.
"""

import argparse
import csv
import math
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
TILE = 640
MIN_OVERLAP = 64  # pixels shared by neighbouring tiles
GAP = 4  # boxes closer than this are merged
MIN_VISIBLE = 0.3  # part of a box a tile must hold to keep its label
SITE_DISTANCE = 100  # km: events closer than this are the same place
SHARES = {"train": 0.7, "val": 0.15, "test": 0.15}
NEGATIVES_PER_POSITIVE = 2  # training only; val and test keep every tile


def read_boxes(path, width, height):
    boxes = []
    for line in path.read_text().splitlines():
        _, x, y, w, h = map(float, line.split())
        boxes.append(
            [(x - w / 2) * width, (y - h / 2) * height,
             (x + w / 2) * width, (y + h / 2) * height]
        )  # fmt: skip
    return boxes


def merge_boxes(boxes, gap=GAP):
    """Join boxes until no two are within `gap` pixels of each other."""
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        result = []
        for box in boxes:
            for other in result:
                if (
                    box[0] <= other[2] + gap and other[0] <= box[2] + gap
                    and box[1] <= other[3] + gap and other[1] <= box[3] + gap
                ):  # fmt: skip
                    other[:2] = [min(a, b) for a, b in zip(other[:2], box[:2])]
                    other[2:] = [max(a, b) for a, b in zip(other[2:], box[2:])]
                    merged = True
                    break
            else:
                result.append(box)
        boxes = result
    return boxes


def centre(data, event, granule_name):
    """(latitude, longitude) of a granule footprint, searched in each data folder."""
    paths = [d / "raw" / event / granule_name / "Inventory_Metadata.xml" for d in data]
    text = next((p for p in paths if p.exists()), paths[0]).read_text()
    lat = [float(v) for v in re.findall(r"<LATITUDE>(.*?)</LATITUDE>", text)]
    lon = [float(v) for v in re.findall(r"<LONGITUDE>(.*?)</LONGITUDE>", text)]
    return sum(lat) / len(lat), sum(lon) / len(lon)


def distance(a, b):
    """Great circle distance in km."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 12742 * math.asin(math.sqrt(h))


def group_sites(centres):
    """Site number of each event; nearby events share one (single linkage)."""
    site = {event: i for i, event in enumerate(sorted(centres))}
    for a in centres:
        for b in centres:
            if site[a] != site[b] and distance(centres[a], centres[b]) < SITE_DISTANCE:
                old = site[b]
                site.update({e: site[a] for e, s in site.items() if s == old})
    return site


def split_sites(samples, seed):
    """Assign whole sites to splits, balancing images with and without hotspots."""
    counts = defaultdict(lambda: [0, 0])  # site -> [positive, negative] images
    for s in samples:
        counts[s["site"]][0 if s["boxes"] else 1] += 1
    order = sorted(counts)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda s: -counts[s][0])  # stable: ties stay shuffled
    totals = [sum(c[i] for c in counts.values()) for i in (0, 1)]
    have = {name: [0, 0] for name in SHARES}
    split = {}
    for site in order:
        kind = 0 if counts[site][0] else 1
        name = max(SHARES, key=lambda n: SHARES[n] - have[n][kind] / totals[kind])
        split[site] = name
        for i in (0, 1):
            have[name][i] += counts[site][i]
    return split


def offsets(size):
    if size <= TILE:
        return [0]
    n = math.ceil((size - TILE) / (TILE - MIN_OVERLAP)) + 1
    return [round(i * (size - TILE) / (n - 1)) for i in range(n)]


def tile_labels(boxes, left, top):
    """YOLO lines for one tile, and whether it cuts off a box too small to label."""
    lines, cut = [], False
    for x0, y0, x1, y1 in boxes:
        cx0, cy0 = max(x0 - left, 0), max(y0 - top, 0)
        cx1, cy1 = min(x1 - left, TILE), min(y1 - top, TILE)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        full = min((x1 - x0) * (y1 - y0), TILE * TILE)
        if (cx1 - cx0) * (cy1 - cy0) < MIN_VISIBLE * full:
            cut = True
            continue
        lines.append(
            f"0 {(cx0 + cx1) / 2 / TILE:.6f} {(cy0 + cy1) / 2 / TILE:.6f} "
            f"{(cx1 - cx0) / TILE:.6f} {(cy1 - cy0) / TILE:.6f}\n"
        )
    return lines, cut


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, nargs="+", default=[ROOT / "data/THRAWS"]
    )
    parser.add_argument("--samples", type=Path, default=ROOT / "dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "dataset_yolo")
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    excluded = set(args.exclude.read_text().split()) if args.exclude else set()

    samples, centres = [], {}
    for row in csv.DictReader(open(args.samples / "manifest.csv")):
        name = f"{row['event']}_{row['granule']}"
        if row["status"] != "ok" or name in excluded:
            continue
        if row["event"] not in centres:
            centres[row["event"]] = centre(args.data, row["event"], row["granule_name"])
        image = args.samples / "images" / f"{name}.png"
        width, height = Image.open(image).size
        boxes = read_boxes(args.samples / "labels" / f"{name}.txt", width, height)
        samples.append(
            {"name": name, "event": row["event"], "image": image,
             "raw_boxes": len(boxes), "boxes": merge_boxes(boxes)}
        )  # fmt: skip
    sites = group_sites(centres)
    for s in samples:
        s["site"] = sites[s["event"]]
    split = split_sites(samples, args.seed)

    if args.out.exists():
        shutil.rmtree(args.out)
    tiles = {name: [] for name in SHARES}
    for s in samples:
        with Image.open(s["image"]) as image:
            width, height = image.size
        for top in offsets(height):
            for left in offsets(width):
                lines, cut = tile_labels(s["boxes"], left, top)
                if lines or not cut:  # an unlabelled piece of fire is no negative
                    tiles[split[s["site"]]].append((s, left, top, lines))

    positives = [t for t in tiles["train"] if t[3]]
    negatives = [t for t in tiles["train"] if not t[3]]
    keep = min(len(negatives), NEGATIVES_PER_POSITIVE * len(positives))
    tiles["train"] = positives + random.Random(args.seed).sample(negatives, keep)

    for name, chosen in tiles.items():
        for folder in ("images", "labels"):
            (args.out / name / folder).mkdir(parents=True)
        by_image = defaultdict(list)
        for s, left, top, lines in chosen:
            by_image[s["image"]].append((left, top, lines))
        for path, parts in by_image.items():
            image = Image.open(path)
            for left, top, lines in parts:
                stem = f"{path.stem}_{left}_{top}"
                image.crop((left, top, left + TILE, top + TILE)).save(
                    args.out / name / "images" / f"{stem}.png"
                )
                (args.out / name / "labels" / f"{stem}.txt").write_text("".join(lines))

    # No "path:" line: Ultralytics then uses the folder of data.yaml, so the dataset
    # still works after being copied to another machine.
    (args.out / "data.yaml").write_text(
        "train: train/images\nval: val/images\ntest: test/images\n"
        "names:\n  0: hotspot\n"
    )
    with open(args.out / "split.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "site", "split", "boxes"])
        writer.writerows(
            [s["name"], s["site"], split[s["site"]], len(s["boxes"])] for s in samples
        )

    before = sum(s["raw_boxes"] for s in samples)
    after = sum(len(s["boxes"]) for s in samples)
    print(f"{len(samples)} images, boxes {before} -> {after} after merging")
    for name in SHARES:
        mine = [s for s in samples if split[s["site"]] == name]
        print(
            f"{name}: {len({s['site'] for s in mine})} sites, {len(mine)} images "
            f"({sum(bool(s['boxes']) for s in mine)} with hotspots), "
            f"{sum(len(s['boxes']) for s in mine)} boxes, {len(tiles[name])} tiles "
            f"({sum(bool(t[3]) for t in tiles[name])} with hotspots)"
        )
        print("   ", ", ".join(sorted({re.sub(r"(_NE)?(_\d+)+$", "", s["event"])
                                        for s in mine if s["boxes"]})))  # fmt: skip


if __name__ == "__main__":
    main()
