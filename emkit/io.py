"""Input loaders: bytes (an upload or a file) -> the data a tool's `run` expects, chosen by the tool's `input_kind`.

Kinds:  image  -> 2-D float array (first plane / channel of a TIFF, PNG or JPEG)
        stack  -> 3-D float array (t or z, y, x) from a multi-page TIFF
        volume -> same as stack (z, y, x); tools document the voxel size parameter they need
        table  -> pandas DataFrame from CSV / TSV
        text   -> str (FASTA, VCF, PDB, ... parsed by the tool itself)
        halves -> dict(half1, half2): two half-maps/half-set averages from a .npz (arrays half1, half2, or the
                  first two arrays) or a 2-section TIFF/MRC (two 2-D images)
        none   -> no upload (the tool simulates or uses only parameters)
Image-like kinds also read MRC files (.mrc, .mrcs, .map, .st, .ali, .rec), the standard EM format (`read_mrc`).
Projects add kinds here (one function each) and list them in KINDS.
"""
from __future__ import annotations

import io as _io
from pathlib import Path

import numpy as np

MAX_UPLOAD = 200 * 1024 * 1024


def _tiff(data: bytes) -> np.ndarray:
    import tifffile
    return tifffile.imread(_io.BytesIO(data)).astype(np.float32)


MRC_EXT = (".mrc", ".mrcs", ".map", ".st", ".ali", ".rec")
_MRC_MODES = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16, 12: np.float16}


def read_mrc(data: bytes) -> np.ndarray:
    """Minimal MRC/CCP4 reader (MRC2014 modes 0, 1, 2, 6, 12): returns (sections, y, x) or (y, x) float32."""
    if len(data) < 1024:
        raise ValueError("not an MRC file (shorter than the 1024-byte header)")
    hdr = np.frombuffer(data[:1024], dtype="<i4")
    nx, ny, nz, mode = (int(v) for v in hdr[:4])
    endian = "<"
    if not (0 < nx < 100000 and 0 < ny < 100000):
        hdr = np.frombuffer(data[:1024], dtype=">i4")
        nx, ny, nz, mode = (int(v) for v in hdr[:4])
        endian = ">"
    if mode not in _MRC_MODES or not (0 < nx < 100000 and 0 < ny < 100000 and 0 < nz < 100000):
        raise ValueError(f"unsupported or corrupt MRC header (mode {mode}, size {nx}x{ny}x{nz})")
    nsym = int(hdr[23])
    dt = np.dtype(_MRC_MODES[mode]).newbyteorder(endian)
    n = nx * ny * nz
    arr = np.frombuffer(data, dtype=dt, count=n, offset=1024 + nsym)
    arr = arr.reshape(nz, ny, nx).astype(np.float32)
    return arr[0] if nz == 1 else arr


def write_mrc(path, arr: np.ndarray, pixel: float = 1.0) -> None:
    """Write a float32 MRC file (2-D or 3-D array) with the pixel size in the header (for tests and exports)."""
    a = np.asarray(arr, np.float32)
    a3 = a[None] if a.ndim == 2 else a
    nz, ny, nx = a3.shape
    hdr = np.zeros(256, "<i4")
    hdr[:4] = nx, ny, nz, 2
    hdr[7:10] = nx, ny, nz
    hdr_f = hdr.view("<f4")
    hdr_f[10:13] = nx * pixel, ny * pixel, nz * pixel
    hdr_f[13:16] = 90.0
    hdr[16:19] = 1, 2, 3
    hdr_f[19:22] = a3.min(), a3.max(), a3.mean()
    hdr[52] = int.from_bytes(b"MAP ", "little")
    hdr[53] = 0x00004444
    Path(path).write_bytes(hdr.tobytes() + a3.astype("<f4").tobytes())


def _raster(data: bytes, name: str) -> np.ndarray:
    if name.lower().endswith(MRC_EXT):
        return read_mrc(data)
    if name.lower().endswith((".tif", ".tiff")):
        return _tiff(data)
    from PIL import Image
    im = Image.open(_io.BytesIO(data))
    return np.asarray(im.convert("F") if im.mode not in ("I;16", "I") else im, dtype=np.float32)


def load_image(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    while a.ndim > 2:  # first plane; an RGB(A) last axis becomes its first channel
        a = a[..., 0] if a.shape[-1] in (3, 4) and a.ndim == 3 and a.shape[0] > 4 else a[0]
    return a


def load_stack(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    if a.ndim == 2:
        a = a[None]
    while a.ndim > 3:
        a = a[:, 0]
    return a


def load_table(data: bytes, name: str = ""):
    import pandas as pd
    sep = "\t" if name.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(_io.BytesIO(data), sep=sep)


def load_text(data: bytes, name: str = "") -> str:
    return data.decode("utf-8", errors="replace")


def load_halves(data: bytes, name: str = "") -> dict:
    if name.lower().endswith(".npz"):
        z = np.load(_io.BytesIO(data), allow_pickle=False)
        keys = list(z.keys())
        k1, k2 = ("half1", "half2") if {"half1", "half2"} <= set(keys) else (keys + [None, None])[:2]
        if k2 is None:
            raise ValueError("the .npz needs two arrays (half1, half2)")
        return {"half1": z[k1].astype(np.float32), "half2": z[k2].astype(np.float32)}
    a = load_stack(data, name)
    if len(a) != 2:
        raise ValueError(f"expected 2 sections (two half-set images), found {len(a)}; use a .npz for 3-D maps")
    return {"half1": a[0], "half2": a[1]}


KINDS = {"halves": load_halves, "image": load_image, "stack": load_stack, "volume": load_stack, "table": load_table,
         "text": load_text}


def load(kind: str, data: bytes, name: str = ""):
    if kind == "none":
        raise ValueError("this tool takes no input file")
    if kind not in KINDS:
        raise ValueError(f"no loader for input kind {kind!r}")
    if len(data) > MAX_UPLOAD:
        raise ValueError("file too large (limit 200 MB)")
    return KINDS[kind](data, name)


def load_path(kind: str, path: str | Path):
    p = Path(path)
    return load(kind, p.read_bytes(), p.name)
