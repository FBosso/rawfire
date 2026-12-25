#!/usr/bin/env python3
"""Download what build_dataset.py needs: THRAWS raw bands and the matching L1C.

Raw data come from the THRAWS archives on Zenodo. Only B8A, B11, B12 and the
metadata are pulled out of the zips, with HTTP range requests. L1C products are
taken from Google's public Sentinel-2 bucket. No account is needed for either.

Usage:
    python fetch_data.py                                  # everything
    python fetch_data.py --events Greece_5 Etna_00        # some events
    python fetch_data.py --out /Volumes/Disk/THRAWS

Files already downloaded are skipped, so an interrupted run can be restarted.
"""

import argparse
import io
import json
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ZENODO = "https://zenodo.org/records/8367083/files/{}?download=1"
BUCKET = "gcp-public-data-sentinel-2"
ZIPS = range(1, 18)
BANDS = ("B8A", "B11", "B12")


def get(url, start=None, end=None):
    """Bytes of `url`, or of its range start..end, retrying on network errors."""
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for attempt in range(12):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=300) as response:
                data = response.read()
            if start is not None and len(data) != end - start + 1:
                raise IOError("incomplete range")
            return data
        except urllib.error.HTTPError as error:
            if error.code == 404 or attempt == 11:
                raise
            time.sleep(int(error.headers.get("Retry-After") or 30))
        except Exception:
            if attempt == 11:
                raise
            time.sleep(15)


class RemoteFile(io.RawIOBase):
    """Read-only seekable view of a URL, enough for zipfile to list its content."""

    def __init__(self, url):
        self.url, self.position = url, 0
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=300) as response:
            self.size = int(response.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        length = min(len(buffer), self.size - self.position)
        if length <= 0:
            return 0
        buffer[:length] = get(self.url, self.position, self.position + length - 1)
        self.position += length
        return length


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def canonical(event, products):
    """Name of a raw event in L1C_files.json: the two sometimes differ."""
    if event in products:
        return event
    for pattern, replacement in (
        (r"_(\d\d)_NE$", r"_NE_\1"),
        (r"^(Karangetang|Raung)_\d_(\d\d)$", r"\1_\2"),
    ):
        name = re.sub(pattern, replacement, event)
        if name in products:
            return name
    return None


def wanted(name):
    return name.endswith("/Inventory_Metadata.xml") or (
        "/TIF/" in name and name.endswith(tuple(f"_{b}.tif" for b in BANDS))
    )


def index_raw(products, events):
    """{event: [(zip url, zip entry, path below raw/)]} for the files to fetch."""
    files = {}
    for number in ZIPS:
        url = ZENODO.format(f"{number}.zip")
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 1 << 20)) as archive:
            for entry in archive.infolist():
                folder, _, rest = entry.filename.partition("/")
                event = canonical(folder, products)
                if not wanted(entry.filename) or event is None:
                    continue
                if events is None or event in events:
                    files.setdefault(event, []).append((url, entry, f"{event}/{rest}"))
        print(f"indexed {number}.zip", flush=True)
    return files


def fetch_raw(out, url, entry, name):
    path = out / "raw" / name
    if path.exists() and path.stat().st_size == entry.file_size:
        return
    # Local file header (30 bytes), name and extra field precede the data.
    end = entry.header_offset + 30 + len(entry.filename.encode()) + 256
    block = get(url, entry.header_offset, end + entry.compress_size - 1)
    name_length, extra_length = struct.unpack("<HH", block[26:30])
    start = 30 + name_length + extra_length
    data = block[start : start + entry.compress_size]
    if entry.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != entry.CRC:
        raise IOError(f"checksum mismatch: {name}")
    save(path, data)


def fetch_l1c(out, event, product):
    tile = product.split("_")[5][1:]
    prefix = f"tiles/{tile[:2]}/{tile[2]}/{tile[3:]}/{product}.SAFE/"
    query = urllib.parse.urlencode({"prefix": prefix, "fields": "items(name,size)"})
    listing = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?{query}"
    suffixes = tuple(f"_{b}.jp2" for b in BANDS)
    items = [
        i
        for i in json.loads(get(listing)).get("items", [])
        if i["name"] == prefix + "MTD_MSIL1C.xml"
        or ("/IMG_DATA/" in i["name"] and i["name"].endswith(suffixes))
    ]
    if len(items) != 1 + len(BANDS):
        print(f"  {event}: incomplete L1C product left out: {product}", flush=True)
        return
    for item in items:
        path = out / "l1c" / event / product / item["name"][len(prefix) :]
        if path.exists() and path.stat().st_size == int(item["size"]):
            continue
        url = f"https://storage.googleapis.com/{BUCKET}/"
        data = get(url + urllib.parse.quote(item["name"]))
        if len(data) != int(item["size"]):
            raise IOError(f"incomplete download: {item['name']}")
        save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "data/THRAWS")
    parser.add_argument("--events", nargs="+", help="default: all")
    args = parser.parse_args()
    products = json.loads(get(ZENODO.format("L1C_files.json")))
    files = index_raw(products, set(args.events) if args.events else None)
    missing = set(args.events or []) - set(files)
    if missing:
        print("no raw data for:", ", ".join(sorted(missing)))

    def one(event):
        for product in products[event]:
            fetch_l1c(args.out, event, product)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda f: fetch_raw(args.out, *f), files[event]))

    failed = []
    with ThreadPoolExecutor(3) as pool:
        futures = {pool.submit(one, event): event for event in sorted(files)}
        for count, future in enumerate(as_completed(futures), 1):
            event = futures[future]
            try:
                future.result()
                print(f"{event} done ({count}/{len(files)})", flush=True)
            except Exception as error:
                failed.append(event)
                print(f"{event} FAILED: {error!r}", flush=True)
    if failed:
        raise SystemExit(f"failed, run again: {', '.join(sorted(failed))}")


if __name__ == "__main__":
    main()
