"""Audit vendored files; optionally regenerate the patch from verified upstream source."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Extracted, original FlashAttention 2.8.3 source")
    parser.add_argument("--write-patch", action="store_true")
    args = parser.parse_args()
    if args.write_patch and args.source is None:
        parser.error("--write-patch requires --source")
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "UPSTREAM.json").read_text())
    changed = []
    patch = []
    for name, expected in manifest["vendored_files_sha256"].items():
        local = root / name
        if args.source is not None and sha256(args.source / name) != expected:
            raise ValueError(f"Upstream source does not match the pinned manifest: {name}")
        if sha256(local) != expected:
            changed.append(name)
            if args.source is not None:
                patch.extend(difflib.unified_diff(
                    (args.source / name).read_text().splitlines(True), local.read_text().splitlines(True),
                    fromfile="a/" + name, tofile="b/" + name,
                ))
    print(f"Upstream {manifest['version']}: {len(manifest['vendored_files_sha256'])} vendored files, "
          f"{len(changed)} modified")
    print("\n".join(changed))
    if args.write_patch:
        (root / "upstream.patch").write_text("".join(patch))
    elif args.source is not None:
        print("".join(patch), end="")


if __name__ == "__main__":
    main()
