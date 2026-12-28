"""Download one part of PID2Graph into data/<part>/.

    python scripts/fetch_data.py open100      # the 12 real drawings, about 7 MB
    python scripts/fetch_data.py synthetic    # 250 generated drawings, about 47 MB
    python scripts/fetch_data.py dataset_pid --limit 60
"""

import argparse
from pathlib import Path, PurePosixPath

from drawing_photos.remote_zip import open_remote_zip

FOLDERS = {
    "open100": "PID2Graph/Complete/PID2Graph OPEN100/",
    "synthetic": "PID2Graph/Complete/PID2Graph Synthetic/",
    "dataset_pid": "PID2Graph/Complete/Dataset PID/",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=FOLDERS)
    parser.add_argument("--limit", type=int, help="only drawings numbered below this")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    target = args.out / args.part
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    with open_remote_zip() as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.startswith(FOLDERS[args.part]):
                continue
            name = PurePosixPath(info.filename)
            if args.limit is not None and int(name.stem) >= args.limit:
                continue
            path = target / name.name
            if not path.exists() or path.stat().st_size != info.file_size:
                path.write_bytes(archive.read(info))
            count += 1
    print(f"{count} files in {target}")


if __name__ == "__main__":
    main()
