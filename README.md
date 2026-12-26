---
noteId: "ca943d10004611f2bc09415b16f6f3ed"
tags: []

---

# rawfire

Detecting hotspots (wildfires and volcanic eruptions) with YOLO **directly on Sentinel-2
raw data**, without first processing them to L1C.

The project builds on [PyRawS](https://github.com/ESA-PhiLab/PyRawS), ESA Φ-lab's toolbox
for Sentinel-2 raw data, and uses its ideas to train a detector on the raw images.

![How rawfire works on a real raw image of a wildfire in Greece: hotspots are found on L1C, moved onto the raw image as training labels, and then detected by YOLO on the raw image alone](docs/how_it_works.jpg)

## How it works

Labelling hotspots by hand on raw data is hard, but the matching L1C product allows a
spectral method to find them. So the labels are made on L1C and moved to raw:

1. Coarse-coregister the raw bands B8A, B11 and B12 (PyRawS).
2. Crop the L1C tiles to the footprint of the raw granule.
3. Detect hotspots on L1C with the S2Pix spectral method (in PyRawS).
4. Match L1C and raw with SuperPoint + LightGlue and estimate a homography, following the
   PyRawS example.
5. Project the hotspot pixels onto the raw image and write YOLO boxes (one class).

L1C is used only to make the labels. The model sees raw images only.

## Setup

Tested on an Apple Silicon Mac. You need [uv](https://docs.astral.sh/uv/), which also gets
Python 3.10 if you don't have it.

    git clone --recurse-submodules https://github.com/FBosso/rawfire.git
    cd rawfire
    printf "PYRAWS_HOME_PATH = '%s'\nDATA_PATH = '%s'\n" "$PWD/PyRawS" "$PWD/PyRawS/data" \
        > PyRawS/pyraws/sys_cfg.py

    uv sync

PyRawS is a git submodule in `PyRawS/`, pinned to the version this project was tested with.
If that folder is empty, run `git submodule update --init`.

## 1. Download the data

    uv run fetch_data.py                      # all events, into data/THRAWS
    uv run fetch_data.py --events Greece_5    # one event, to try it out

Raw bands come from [THRAWS](https://zenodo.org/records/8367083) (CC BY 4.0), the matching
L1C products from Google's public Sentinel-2 bucket. `--out` chooses another folder, for
example on an external disk; pass the same folder to the next steps with `--data`.

## 2. Build the samples

    uv run build_dataset.py

Writes `dataset/`: `images/`, `labels/`, `overlays/` to check the labels by eye, and
`manifest.csv` with the outcome of every granule. Granules with an unreliable homography or
too little L1C coverage are skipped. A rerun skips granules already in the manifest.

## 3. Prepare the YOLO dataset

    uv run prepare_yolo.py

Merges touching boxes, splits train/val/test by place (sites at least 100 km apart) and cuts
640 px tiles into `dataset_yolo/`. To drop images with wrong labels, list their names in a
file and pass `--exclude wrong.txt`.

## 4. Train

Training needs a newer PyTorch than labelling, so it gets its own environment, `.venv-train`.
uv creates it on the first run.

    export UV_PROJECT_ENVIRONMENT=.venv-train
    uv run --only-group train train.py              # Apple GPU
    uv run --only-group train train.py --device 0   # NVIDIA GPU
    unset UV_PROJECT_ENVIRONMENT

## Current results

The dataset has 799 raw images, 198 of them with hotspots. A first baseline (YOLO11n
pretrained on COCO, stopped after 79 of 100 epochs) reached **mAP50 0.30 on validation**.
The test sites have not been evaluated yet.

This is a starting point, not a finished detector. Labels are automatic and have not been
reviewed, there are few positive images, and many hotspots are only a few pixels wide.

## To do

- [ ] Check the overlays and remove wrong labels (start with the `_NE` "non-event" events)
- [ ] Try smaller tiles enlarged to 640 px, to help with small hotspots
- [ ] Evaluate on the test sites

## License

The code in this repository is released under the [MIT License](LICENSE). PyRawS, THRAWS and
Sentinel-2 data keep their own licenses. Training uses
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0 licensed.
