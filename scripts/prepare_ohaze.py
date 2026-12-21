import argparse
from io import BytesIO
import json
from pathlib import Path
import random
import re
import zipfile

from PIL import Image, ImageOps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data/O-HAZE.zip"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        pairs = {}
        for filename in archive.namelist():
            match = re.fullmatch(r"(\d+)_outdoor_(GT|hazy)\.jpe?g", Path(filename).name, re.I)
            if match:
                scene, kind = match.groups()
                pairs.setdefault(scene, {})[kind.lower()] = filename
        scenes = sorted(key for key, pair in pairs.items() if set(pair) == {"gt", "hazy"})
        if len(scenes) < 36:
            raise ValueError(f"Expected at least 36 paired O-HAZE scenes, found {len(scenes)}")
        random.Random(42).shuffle(scenes)
        rows = []
        for i, scene in enumerate(scenes[:36]):
            split = "train" if i < 26 else "val" if i < 31 else "test"
            row = {"scene": scene, "split": split}
            for kind, target in (("hazy", "hazy"), ("gt", "clean")):
                path = Path("ohaze") / target / f"{scene}.png"
                dest = args.output / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(BytesIO(archive.read(pairs[scene][kind]))) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    image.save(dest)
                row[target] = str(path)
            rows.append(row)
    (args.output / "pairs.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
