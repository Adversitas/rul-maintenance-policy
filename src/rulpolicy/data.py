"""NASA C-MAPSS turbofan data: download, integrity check, loading."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
MIRROR = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
# Engines and rows documented by NASA for the run-to-failure files.
EXPECTED = {
    "FD001": (100, 20631),
    "FD002": (260, 53759),
    "FD003": (100, 24720),
    "FD004": (249, 61249),
}
SHA256 = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
}


def download(raw_dir: Path) -> None:
    """Fetch every file that is missing and check all of them against pinned hashes."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        path = raw_dir / name
        if not path.exists():
            urllib.request.urlretrieve(f"{MIRROR}/{name}", path)
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != digest:
            raise ValueError(f"{name}: unexpected content (sha256 {found})")


def load(raw_dir: Path, kind: str, subset: str) -> np.ndarray:
    """Rows of [engine, cycle, 3 settings, 21 sensors], sorted by engine then cycle."""
    rows = np.loadtxt(raw_dir / f"{kind}_{subset}.txt")
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]


def load_final_rul(raw_dir: Path, subset: str) -> np.ndarray:
    """True remaining life at the last recorded cycle of each official test engine."""
    return np.loadtxt(raw_dir / f"RUL_{subset}.txt")
