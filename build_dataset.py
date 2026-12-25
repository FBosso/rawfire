#!/usr/bin/env python3
"""Build YOLO samples on Sentinel-2 raw granules, labelled from the matching L1C product.

For each granule:
  1. coarse-coregister the raw bands (B8A, B11, B12)
  2. crop the L1C tiles to the granule footprint
  3. detect hotspots on L1C with the S2Pix spectral method
  4. match L1C and raw with LightGlue and estimate a homography
  5. project the hotspot pixels onto raw and save YOLO labels and an overlay

Every raw granule of an event is processed; no database entry is needed.

Usage:
    .venv/bin/python build_dataset.py --data data/THRAWS
    .venv/bin/python build_dataset.py --events Greece_5 --granules 2 3 5
"""

import argparse
import ast
import contextlib
import csv
import functools
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Use the PyRawS sources in this folder: they hold the event database and local paths.
sys.path.insert(0, str(ROOT / "PyRawS"))
sys.path.insert(1, str(ROOT / "PyRawS/scripts_and_studies/hta_detection_algorithms"))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd
from pyraws.l1.l1_event import L1C_event
from pyraws.raw.raw_event import Raw_event
from s2pix_detector import s2pix_detector
from skimage.measure import label, regionprops

BANDS = ["B8A", "B11", "B12"]  # NIR, SWIR1, SWIR2: the order s2pix_detector expects
RAW_MAX = 4095.0  # raw data are 12 bit
MIN_INLIERS = 20
MAX_MEDIAN_ERROR = 3.0  # pixels
MIN_COVERAGE = 0.9  # part of the raw image that L1C must cover to be labelled


def open_raw(data, event):
    raw_event = Raw_event()
    raw_event.from_path(str(data / "raw" / event), BANDS, verbose=False)
    return raw_event


def load_raw(raw_event, granule):
    """Coregistered granule, its footprint and the window where all bands exist.

    Coregistration shifts B11 and B12, leaving empty strips. PyRawS fills them from
    the neighbouring granules when it can; what is still empty is cropped away.
    """
    try:
        registered = raw_event.coarse_coregistration(
            granules_idx=[granule], use_complementary_granules=True
        )
        image = registered.as_tensor().numpy()
    except Exception as error:
        print(f"  no filling from neighbours ({type(error).__name__})")
        registered = raw_event.coarse_coregistration(granules_idx=[granule])
        image = registered.as_tensor().numpy()
    valid = image > 0
    # A row or column is kept if each band has data in more than half of it.
    rows = np.flatnonzero((valid.mean(axis=1) > 0.5).all(axis=1))
    cols = np.flatnonzero((valid.mean(axis=0) > 0.5).all(axis=1))
    window = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    return image, registered.get_bands_coordinates()["B8A"], window


def load_l1c(data, event, footprint, granule):
    """L1C reflectance cropped to the raw footprint, as (H, W, 3)."""
    l1c = L1C_event()
    l1c.from_path(str(data / "l1c" / event), BANDS, verbose=False)
    # PyRawS writes its temporary mosaics in the working directory.
    with tempfile.TemporaryDirectory() as tmp, _chdir(tmp):
        path = l1c.crop_tile(
            footprint, tmp, out_name_ending=str(granule), verbose=False
        )
        with rasterio.open(path) as src:
            image = src.read().astype(np.float32).transpose(1, 2, 0)
    # Processing baseline 04.00 onwards adds 1000 to the digital numbers.
    products = (data / "l1c" / event).glob("S2*")
    baselines = [int(p.name.split("_N")[1][:4]) for p in products]
    if baselines and min(baselines) >= 400:
        image = np.clip(image - 1000, 0, None)
    return image / 10000.0


@contextlib.contextmanager
def _chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def grayscale(band):
    """Contrast-stretched 8 bit image used only for feature matching."""
    low, high = np.percentile(band[band > 0], (1, 99))
    return (np.clip((band - low) / (high - low), 0, 1) * 255).astype(np.uint8)


@functools.cache
def matching_models():
    return (
        SuperPoint(max_num_keypoints=4096).eval(),
        LightGlue(features="superpoint").eval(),
    )


def estimate_homography(l1c, raw):
    """Homography from L1C pixels to raw pixels, matched on B8A."""
    torch.manual_seed(0)
    cv2.setRNGSeed(0)
    extractor, matcher = matching_models()
    with torch.no_grad():
        feats = [
            extractor.extract(torch.from_numpy(grayscale(img[..., 0]))[None] / 255.0)
            for img in (l1c, raw)
        ]
        matches = matcher({"image0": feats[0], "image1": feats[1]})
    f0, f1, matches = [rbd(x) for x in (*feats, matches)]
    pairs = matches["matches"]
    src = f0["keypoints"][pairs[:, 0]].numpy()
    dst = f1["keypoints"][pairs[:, 1]].numpy()
    if len(src) < 4:
        return None, {"matches": len(src), "inliers": 0, "median_error": None}
    H, status = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None, {"matches": len(src), "inliers": 0, "median_error": None}
    inliers = status.ravel().astype(bool)
    projected = cv2.perspectiveTransform(src[inliers][None], H)[0]
    error = float(np.median(np.linalg.norm(projected - dst[inliers], axis=1)))
    return H, {
        "matches": len(src),
        "inliers": int(inliers.sum()),
        "median_error": round(error, 2),
    }


def detect_hotspots(l1c):
    """Pixel coordinates (row, col) of each hotspot on L1C.

    A hotspot is a connected group of alert pixels holding at least one full 3x3
    cluster. The filtered S2Pix map marks only cluster centres, so boxes drawn on
    it would be one pixel short on every side.
    """
    _, centres, alerts = s2pix_detector(torch.from_numpy(l1c))
    centres = centres.numpy() > 0
    regions = regionprops(label(alerts.numpy() > 0))
    return [r.coords for r in regions if centres[r.coords[:, 0], r.coords[:, 1]].any()]


def project_box(pixels, H, width, height):
    """Box (x0, y0, x1, y1) around the four corners of every pixel, in raw space."""
    corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    points = (pixels[:, None, ::-1] + corners).reshape(1, -1, 2).astype(np.float32)
    points = cv2.perspectiveTransform(points, H)[0]
    x0, y0 = np.clip(points.min(axis=0), 0, [width, height])
    x1, y1 = np.clip(points.max(axis=0), 0, [width, height])
    return (x0, y0, x1, y1) if x1 - x0 >= 1 and y1 - y0 >= 1 else None


def database_polygons(event, granule):
    """THRAWS reference polygons for the granule, used only for comparison."""
    with open(ROOT / "PyRawS/pyraws/database/thraws_db.csv") as f:
        row = next((r for r in csv.DictReader(f) if r["ID_event"] == event), None)
    if row is None:
        return []
    boxes = ast.literal_eval(row["bbox_list"]) or {}
    return [np.array(p) for p in boxes.get(granule, [])]


def stretch_rgb(image, scale):
    """B12, B11, B8A as red, green, blue."""
    return (np.clip(image[..., ::-1] / scale, 0, 1) * 255).astype(np.uint8)


def save_overlay(path, l1c, raw, hotspots, boxes, reference, H):
    height, width = raw.shape[:2]
    warped = cv2.warpPerspective(grayscale(l1c[..., 0]), H, (width, height))
    # Red = raw, green = warped L1C: coloured fringes show misalignment.
    check = np.dstack([grayscale(raw[..., 0]), warped, warped])

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    axes[0].imshow(stretch_rgb(l1c, 1.0))
    axes[0].set_title(f"L1C: {len(hotspots)} hotspots")
    for pixels in hotspots:
        (r0, c0), (r1, c1) = pixels.min(axis=0), pixels.max(axis=0)
        axes[0].add_patch(
            plt.Rectangle((c0, r0), c1 - c0 + 1, r1 - r0 + 1, fill=False, ec="cyan")
        )
    axes[1].imshow(stretch_rgb(raw, RAW_MAX))
    axes[1].set_title("Raw: projected boxes (cyan), THRAWS reference (white)")
    for x0, y0, x1, y1 in boxes:
        axes[1].add_patch(
            plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan")
        )
    for polygon in reference:
        axes[1].add_patch(plt.Polygon(polygon, fill=False, ec="white", lw=0.7))
    axes[2].imshow(check)
    axes[2].set_title("Alignment check: raw (red) vs warped L1C (cyan)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def process(data, raw_event, event, granule, out):
    """Write one sample. Returns the manifest row."""
    name = f"{event}_{granule}"
    full, footprint, window = load_raw(raw_event, granule)
    l1c = load_l1c(data, event, footprint, granule)
    raw = full[window]
    origin = np.array([window[1].start, window[0].start])
    H, quality = estimate_homography(l1c, raw)
    row = dict(quality)
    if (
        H is None
        or quality["inliers"] < MIN_INLIERS
        or quality["median_error"] > MAX_MEDIAN_ERROR
    ):
        return {**row, "status": "skipped: homography not reliable"}

    height, width = raw.shape[:2]
    covered = cv2.warpPerspective(
        (l1c[..., 0] > 0).astype(np.uint8), H, (width, height), flags=cv2.INTER_NEAREST
    )
    row["coverage"] = round(float(covered.mean()), 3)
    if row["coverage"] < MIN_COVERAGE:
        return {**row, "status": "skipped: L1C covers too little"}

    hotspots = detect_hotspots(l1c)
    boxes = [project_box(p, H, width, height) for p in hotspots]
    boxes = [b for b in boxes if b is not None]

    for folder in ("images", "labels", "overlays"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(out / "images" / f"{name}.png"),
        cv2.cvtColor(stretch_rgb(raw, RAW_MAX), cv2.COLOR_RGB2BGR),
    )
    # One class, "hotspot". YOLO format: class x_centre y_centre width height.
    (out / "labels" / f"{name}.txt").write_text(
        "".join(
            f"0 {(x0 + x1) / 2 / width:.6f} {(y0 + y1) / 2 / height:.6f} "
            f"{(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}\n"
            for x0, y0, x1, y1 in boxes
        )
    )
    reference = [p - origin for p in database_polygons(event, granule)]
    save_overlay(
        out / "overlays" / f"{name}.png", l1c, raw, hotspots, boxes, reference, H
    )
    return {**row, "status": "ok", "hotspots": len(hotspots), "boxes": len(boxes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/THRAWS")
    parser.add_argument("--events", nargs="+", help="default: all events in --data")
    parser.add_argument("--granules", type=int, nargs="+", help="default: all")
    parser.add_argument("--out", type=Path, default=ROOT / "dataset")
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    events = args.events or sorted(
        p.name for p in (data / "raw").iterdir() if p.is_dir()
    )
    out.mkdir(parents=True, exist_ok=True)
    fields = ["event", "granule", "granule_name", "status", "matches", "inliers",
              "median_error", "coverage", "hotspots", "boxes"]  # fmt: skip
    # Granules already in the manifest are not redone, so a run can be resumed.
    path = out / "manifest.csv"
    rows = list(csv.DictReader(open(path))) if path.exists() else []
    rows = [r for r in rows if not r["status"].startswith("failed")]
    done = {(r["event"], int(r["granule"])) for r in rows}
    with open(path, "w", newline="") as f:
        manifest = csv.DictWriter(f, fields)
        manifest.writeheader()
        manifest.writerows(rows)
        f.flush()
        for event in events:
            names = sorted(p.name for p in (data / "raw" / event).glob("S2*"))
            todo = [
                g for g in args.granules or range(len(names)) if (event, g) not in done
            ]
            if not todo:
                continue
            try:
                raw_event = open_raw(data, event)
            except Exception as error:
                raw_event, broken = None, error
            for granule in todo:
                try:
                    if raw_event is None:
                        raise broken
                    row = process(data, raw_event, event, granule, out)
                except Exception as error:
                    row = {"status": f"failed: {type(error).__name__}: {error}"}
                row.update(event=event, granule=granule, granule_name=names[granule])
                manifest.writerow(row)
                f.flush()
                print(f"{event}_{granule}: {row['status']} {row.get('boxes', '')}")


if __name__ == "__main__":
    main()
