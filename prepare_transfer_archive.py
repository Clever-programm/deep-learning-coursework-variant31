"""Create a MonuMAI classification archive with Pillow (python -m pip install Pillow)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

try:
    from PIL import Image, ImageOps, IptcImagePlugin
except ImportError as exc:
    raise SystemExit("Pillow is required: python -m pip install Pillow") from exc

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "monumai_repo" / "MonuMAI_dataset"
CLASSES = ("Baroque", "Gothic", "Hispanic-Muslim", "Renaissance")
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LIMIT = 25_000_000
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
UPSTREAM = "https://github.com/ari-dasci/OD-MonuMAI"
CREDIT_FIELDS = {"creator", "artist", "rights", "copyright", "credit", "source",
                 "webstatement", "usageterms", "license", "attributionname", "attributionurl"}
NOTICE = f"""MonuMAI dataset (University of Granada)
Project: https://monumai.ugr.es/
Source and terms of use: {UPSTREAM}#terms-of-use
Upstream license: Creative Commons Attribution 4.0 International ({LICENSE_URL})
Per-image credit metadata from the source is in image_credits.json, keyed by ZIP path.
Changes: assigned images to train and validation folders, normalized EXIF orientation,
resized with aspect ratio preserved, and re-encoded as RGB JPEG. The original style
labels are retained. VOC detection annotations are outside this classification archive.
"""


def plan_split(source: Path, fraction: float, seed: int) -> dict[str, Path]:
    actual = {path.name for path in source.iterdir() if path.is_dir()}
    if actual != set(CLASSES):
        raise ValueError(f"Expected MonuMAI class directories {CLASSES}, found {sorted(actual)}")
    entries = {}
    seen = {}
    for label in CLASSES:
        files = sorted(path for path in (source / label).iterdir()
                       if path.is_file() and path.suffix.lower() in SUFFIXES)
        by_content = {}
        names = set()
        for path in files:
            name = path.with_suffix(".jpg").name.casefold()
            if name in names:
                raise ValueError(f"Duplicate JPEG output name in {label}: {path.name}")
            names.add(name)
            digest = hashlib.sha256(path.read_bytes()).digest()
            if seen.setdefault(digest, label) != label:
                raise ValueError(f"Identical source image has conflicting class labels: {path}")
            by_content.setdefault(digest, []).append(path)
        if len(by_content) < 2:
            raise ValueError(f"{label} needs at least two distinct images for train and val")
        groups = list(by_content.values())
        random.Random(f"{seed}:{label}").shuffle(groups)
        target = max(1, round(len(files) * fraction))
        validation_count = 0
        for index, group in enumerate(groups):
            # Reserve the last group for train and keep byte-identical copies together.
            split = "train"
            if validation_count < target and index < len(groups) - 1:
                split = "val"
                validation_count += len(group)
            for path in group:
                entries[f"{split}/{label}/{path.with_suffix('.jpg').name}"] = path
    return dict(sorted(entries.items()))


def image_credits(image: Image.Image) -> dict[str, list[str]]:
    credits: dict[str, list[str]] = {}

    def add(key: str, value: str | bytes | None) -> None:
        if value:
            text = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)
            text = text.strip("\x00 \r\n\t")
            if text and text not in credits.setdefault(key, []):
                credits[key].append(text)

    exif = image.getexif()
    add("artist", exif.get(315))
    add("copyright", exif.get(33432))
    add("comment", image.info.get("comment"))
    iptc = IptcImagePlugin.getiptcinfo(image) or {}
    for field, key in ((80, "creator"), (110, "credit"), (115, "source"), (116, "copyright")):
        values = iptc.get((2, field))
        for value in values if isinstance(values, list) else [values]:
            add(key, value)
    xmp = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
    if xmp:
        try:
            root = ElementTree.fromstring(xmp.rstrip(b"\x00") if isinstance(xmp, bytes) else xmp.rstrip("\x00"))
        except ElementTree.ParseError:
            # Preserve unparseable source XMP instead of losing potential credit notices.
            add("unparsed_xmp", xmp)
        else:
            for node in root.iter():
                key = node.tag.rsplit("}", 1)[-1].lower()
                if key in CREDIT_FIELDS:
                    add(key, " ".join(text.strip() for text in node.itertext() if text.strip()))
                for field, value in node.attrib.items():
                    key = field.rsplit("}", 1)[-1].lower()
                    if key in CREDIT_FIELDS:
                        add(key, value)
    return credits


def write_archive(archive: Path, entries: dict[str, Path], edge: int, quality: int) -> None:
    credits = {}
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, path in entries.items():
            try:
                with Image.open(path) as image:
                    metadata = image_credits(image)
                    image.draft("RGB", (edge * 2, edge * 2))
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    rgb.thumbnail((edge, edge), Image.Resampling.LANCZOS)
                    buffer = BytesIO()
                    rgb.save(buffer, "JPEG", quality=quality, optimize=True, progressive=True)
                if metadata:
                    credits[name] = metadata
                bundle.writestr(zipfile.ZipInfo(name), buffer.getvalue(), zipfile.ZIP_DEFLATED, 9)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Could not convert {path}: {exc}") from exc
        bundle.writestr(zipfile.ZipInfo("LICENSE.txt"), NOTICE, zipfile.ZIP_DEFLATED, 9)
        bundle.writestr(zipfile.ZipInfo("image_credits.json"), json.dumps(credits, indent=2, ensure_ascii=False),
                        zipfile.ZIP_DEFLATED, 9)


def verify_archive(archive: Path, entries: dict[str, Path], edge: int) -> dict[str, dict[str, int]]:
    counts = {split: Counter() for split in ("train", "val")}
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        expected = entries.keys() | {"LICENSE.txt", "image_credits.json"}
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError("Archive entries do not match the planned classification dataset")
        for name in entries:
            split, label, _ = name.split("/")
            with Image.open(BytesIO(bundle.read(name))) as image:
                if image.format != "JPEG" or image.mode != "RGB" or max(image.size) > edge:
                    raise ValueError(f"Invalid JPEG in archive: {name}")
                image.load()
            counts[split][label] += 1
        bundle.read("LICENSE.txt")
        if not set(json.loads(bundle.read("image_credits.json"))).issubset(entries):
            raise ValueError("Archive contains credits for unknown images")
    if any(set(per_class) != set(CLASSES) for per_class in counts.values()):
        raise ValueError("Both train and validation must contain every class")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Directory containing the four MonuMAI classes")
    parser.add_argument("--output", type=Path, default=ROOT / "monumai_transfer.zip")
    parser.add_argument("--report", type=Path, default=ROOT / "monumai_transfer_report.json")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--max-dimension", type=int, default=256, help="Starting longest JPEG edge in pixels")
    parser.add_argument("--quality", type=int, default=75, help="Starting JPEG quality (1–95)")
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1 or not 1 <= args.quality <= 95 or args.max_dimension < 1:
        parser.error("Use a validation fraction between 0 and 1, quality 1–95, and a positive dimension")

    source, output, report = (path.resolve() for path in (args.source, args.output, args.report))
    if output == report or any(path.is_relative_to(source) for path in (output, report)):
        parser.error("Use distinct output and report files outside the source dataset")
    if output.suffix.lower() != ".zip" or report.suffix.lower() != ".json":
        parser.error("Use a .zip output path and a .json report path")

    try:
        for path in (output, report):
            if path.exists() and not path.is_file():
                raise ValueError(f"Output path is not a file: {path}")
        entries = plan_split(source, args.validation_fraction, args.seed)
        output.parent.mkdir(parents=True, exist_ok=True)
        report.parent.mkdir(parents=True, exist_ok=True)
        profiles = dict.fromkeys(
            (min(edge, args.max_dimension), min(quality, args.quality))
            for edge, quality in ((args.max_dimension, args.quality), (224, 65), (192, 55), (160, 45), (128, 35))
        )
        attempts = []
        with tempfile.TemporaryDirectory(dir=output.parent) as output_tmp, tempfile.TemporaryDirectory(dir=report.parent) as report_tmp:
            staged_zip = Path(output_tmp) / output.name
            staged_report = Path(report_tmp) / report.name
            for edge, quality in profiles:
                write_archive(staged_zip, entries, edge, quality)
                archive_bytes = staged_zip.stat().st_size
                attempts.append({"max_dimension": edge, "quality": quality, "archive_bytes": archive_bytes})
                if archive_bytes <= LIMIT:
                    break
            counts = verify_archive(staged_zip, entries, edge)
            with staged_zip.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            under_limit = archive_bytes <= LIMIT
            result = {
                "dataset": "MonuMAI",
                "source": UPSTREAM,
                "license": LICENSE_URL,
                "archive": output.name,
                "archive_bytes": archive_bytes,
                "archive_limit_bytes": LIMIT,
                "meets_size_limit": under_limit,
                "zip_compression": "DEFLATE level 9",
                "jpeg_attempts": attempts,
                "split_seed": args.seed,
                "validation_fraction_target": args.validation_fraction,
                "counts_by_split_and_class": counts,
                "archive_images": len(entries),
                "sha256": digest,
            }
            staged_report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            staged_zip.replace(output)
            staged_report.replace(report)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")

    print(f"Saved {output} ({archive_bytes:,} bytes, {len(entries):,} images) and {report}")
    if not under_limit:
        print(f"The archive exceeds {LIMIT:,} bytes after all JPEG profiles at maximum DEFLATE level.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
