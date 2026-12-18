"""Resize archived JPEG and PNG files. Dry run unless --apply is specified."""

import argparse
import sys
from pathlib import Path

from PIL import Image

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strofkabot.image_processor import MAX_SIDE, encode_image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    if not args.directory.is_dir():
        parser.error("expected an attachments directory")

    count = saved = failed = 0
    for path in args.directory.rglob("*"):
        if (
            path.suffix.lower() not in {".jpg", ".jpeg", ".png"}
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        try:
            original = path.stat().st_size
            with Image.open(path) as image:
                if image.format not in {"JPEG", "PNG"} or max(image.size) <= MAX_SIDE:
                    continue
                if getattr(image, "is_animated", False):
                    continue
                encoded = encode_image(image, preserve_png=image.format == "PNG")
            if len(encoded) >= original:
                continue
            if args.apply:
                part = path.with_name(path.name + ".part")
                if part.is_symlink():
                    raise ValueError("unexpected symlink")
                part.write_bytes(encoded)
                part.replace(path)
            saved += original - len(encoded)
            count += 1
        except Exception as error:
            file_id = path.stem if path.stem.isdecimal() else "unknown"
            print(f"Recompression failed id={file_id} ({type(error).__name__})", file=sys.stderr)
            failed += 1

    mode = "Saved" if args.apply else "Would save"
    print(f"{mode} {saved} bytes across {count} files ({failed} failed)")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
