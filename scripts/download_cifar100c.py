"""Download and unpack CIFAR-100-C (Zenodo record 3555552, CC BY 4.0, ~2.9 GB) into data_cache/.

Supports HTTP Range resume with automatic retries if Zenodo drops a long transfer.
Usage:  python scripts/download_cifar100c.py [--dest data_cache]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"
MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download_resumable(url: str, dest: Path, max_retries: int = 20) -> None:
    for attempt in range(1, max_retries + 1):
        existing = dest.stat().st_size if dest.exists() else 0
        req = urllib.request.Request(url)
        if existing > 0:
            req.add_header("Range", f"bytes={existing}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 200:
                    existing = 0
                    mode = "wb"
                elif existing > 0 and status == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                total = resp.headers.get("Content-Length")
                total_bytes = (existing + int(total)) if total else None
                downloaded = existing
                with open(dest, mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_bytes:
                            print(f"\r{100.0 * downloaded / total_bytes:5.1f}% ({downloaded // (1 << 20)} MB)", end="", flush=True)
                print()
                if total_bytes is None or downloaded >= total_bytes:
                    return
        except Exception as exc:
            print(f"\nattempt {attempt}/{max_retries} interrupted at {dest.stat().st_size if dest.exists() else 0} bytes: {exc}")
            time.sleep(min(30, attempt * 2))
    sys.exit(f"Failed to complete download after {max_retries} attempts.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data_cache")
    ap.add_argument("--keep-tar", action="store_true")
    ap.add_argument("--skip-md5", action="store_true")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    tar_path = dest / "CIFAR-100-C.tar"
    if not (tar_path.exists() and not args.skip_md5 and md5_of(tar_path) == MD5):
        print(f"downloading {URL}")
        download_resumable(URL, tar_path)
    if not args.skip_md5:
        got = md5_of(tar_path)
        if got != MD5:
            sys.exit(f"md5 mismatch for {tar_path}: got {got}, expected {MD5}. Retry or pass --skip-md5 if Zenodo updated archive.")
    print("unpacking .npy files")
    with tarfile.open(tar_path) as tar:
        for member in tar:
            p = Path(member.name)
            if p.is_absolute() or ".." in p.parts:
                sys.exit(f"unsafe path in archive: {member.name}")
            if member.isfile() and member.name.endswith(".npy"):
                tar.extract(member, dest)
    root = dest / "CIFAR-100-C"
    print(f"done: {len(list(root.glob('*.npy')))} .npy files in {root}")
    if not args.keep_tar:
        tar_path.unlink()


if __name__ == "__main__":
    main()
