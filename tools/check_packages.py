"""Find installed Python packages with missing files (checks each package's RECORD).

Prints a report and writes tools/broken_packages.txt as "name==version" lines,
ready for: python -m pip install --force-reinstall --no-deps -r tools/broken_packages.txt
"""

import sys
from importlib import metadata
from pathlib import Path

SKIP = {"torch", "torchvision", "torchaudio"}  # replaced by the CUDA build anyway


def main() -> int:
    broken = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name or name.lower() in SKIP:
            continue
        missing = []
        for f in dist.files or []:
            if f.suffix == ".pyc" or "__pycache__" in f.parts:
                continue
            path = Path(f.locate())
            if not path.exists():
                missing.append(str(f))
        if missing:
            broken[f"{name}=={dist.version}"] = missing

    out = Path(__file__).with_name("broken_packages.txt")
    out.write_text("\n".join(sorted(broken)), encoding="utf-8")
    if not broken:
        print("All installed packages are complete.")
    for spec, files in sorted(broken.items()):
        print(f"{spec}: {len(files)} missing, e.g. {files[:3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
