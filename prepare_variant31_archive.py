from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_STORED
import json
from PIL import Image, ImageOps
from prepare_transfer_archive import image_credits

source = Path("monumai_repo/MonuMAI_dataset")
output = Path("data/monumai_variant31.zip")
classes = ("Baroque", "Gothic", "Hispanic-Muslim", "Renaissance")
notice = """MonuMAI architectural style classification dataset
Source: https://github.com/ari-dasci/OD-MonuMAI
License: https://creativecommons.org/licenses/by/4.0/
Changes: EXIF orientation corrected, RGB JPEG, max 299 px,
quality 62. Original filenames and class labels retained.
Per-image credits are stored in image_credits.json.
"""
credits = {}
output.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(output, "w", compression=ZIP_STORED) as archive:
    archive.writestr("README.txt", notice)
    for label in classes:
        paths = sorted((source / label).glob("*.jpg"),
                       key=lambda p: p.name.casefold())
        for path in paths:
            name = f"{label}/{path.name}"
            with Image.open(path) as image:
                metadata = image_credits(image)
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((299, 299), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                image.save(buffer, "JPEG", quality=62,
                           optimize=True, subsampling=2)
            archive.writestr(name, buffer.getvalue())
            if metadata:
                credits[name] = metadata
    archive.writestr("image_credits.json",
                     json.dumps(credits, ensure_ascii=False, indent=2))
assert output.stat().st_size <= 25_000_000
