"""Download Loghub datasets from Zenodo (record 8196385, CC BY 4.0) into data/raw/<name>/.

usage: uv run scripts/download.py HDFS_v1 BGL SSH
"""
import argparse
import hashlib
import tarfile
import zipfile
from pathlib import Path

import httpx

RECORD = "https://zenodo.org/api/records/8196385"


def main(args):
    files = {f["key"]: f for f in httpx.get(RECORD, timeout=60).json()["files"]}
    for name in args.names:
        [key] = [k for k in files if k.split(".")[0] == name]
        meta = files[key]
        out = args.raw / name
        archive = args.raw / key
        if not archive.exists():
            args.raw.mkdir(parents=True, exist_ok=True)
            with httpx.stream("GET", meta["links"]["self"], timeout=600, follow_redirects=True) as resp:
                resp.raise_for_status()
                with open(archive, "wb") as f:
                    for block in resp.iter_bytes(1 << 20):
                        f.write(block)
        algo, expected = meta["checksum"].split(":")
        if hashlib.new(algo, archive.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{key}: checksum mismatch")
        out.mkdir(parents=True, exist_ok=True)
        opener = zipfile.ZipFile if key.endswith(".zip") else tarfile.open
        with opener(archive) as a:
            a.extractall(out, filter="data") if opener is tarfile.open else a.extractall(out)
        print(f"{name}: {sorted(p.name for p in out.rglob('*') if p.is_file())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    main(parser.parse_args())
