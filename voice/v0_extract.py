"""V0 raw-data step: extract archive (12)/(11) with zipfile (path-checked) and download MDVR-KCL.
Skips anything already present. Verifies the KCL zip MD5 against the Zenodo record.
"""
from __future__ import annotations
import os  # added by packaging (DATA_ROOT)

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

from common import DATA

ARCHIVES = {"archive12": Path(os.path.join(os.environ.get("DATA_ROOT", "."), "downloads", 'archive (12).zip')),
            "archive11": Path(os.path.join(os.environ.get("DATA_ROOT", "."), "downloads", 'archive (11).zip'))}
ZENODO_API = "https://zenodo.org/api/records/2867216"
KCL_ZIP = DATA / "kcl_zip" / "26_29_09_2017_KCL.zip"


def safe_extract(zip_path: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.infolist():
            if not str((root / m.filename).resolve()).startswith(str(root)):
                raise RuntimeError(f"unsafe path in {zip_path}: {m.filename}")
        zf.extractall(root)
    print(f"extracted {zip_path.name} -> {out}")


def file_md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_kcl() -> None:
    KCL_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ZENODO_API, timeout=60) as r:
        record = json.loads(r.read())
    (KCL_ZIP.parent / "zenodo_record.json").write_text(json.dumps(record), encoding="utf-8")
    f = record["files"][0]
    if not KCL_ZIP.exists():
        url = f["links"]["self"]
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, KCL_ZIP)
    want = f["checksum"].split(":", 1)[1]
    got = file_md5(KCL_ZIP)
    if got != want:
        raise RuntimeError(f"KCL zip MD5 {got} != Zenodo {want}")
    print(f"KCL zip MD5 OK ({got})")
    if not (DATA / "kcl").exists():
        safe_extract(KCL_ZIP, DATA / "kcl")


if __name__ == "__main__":
    for name, zp in ARCHIVES.items():
        if not (DATA / name).exists():
            safe_extract(zp, DATA / name)
        else:
            print(f"{name} already extracted")
    get_kcl()
