"""
Builds the MRI slice atlases used by the website's MRI viewer.

Input : data/mri/colin27_t1_1mm.nii.gz
        Colin 27 average brain (MNI): one person scanned 27 times and averaged, T1-weighted,
        1 mm isotropic, whole head (Holmes et al., J. Comput. Assist. Tomogr. 22(2):324-333, 1998).
        File obtained from the FieldTrip GitHub repository (template/anatomy/single_subj_T1_1mm.nii).
        Copyright (C) 1993-2009 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological
        Institute, McGill University (full notice in data/mri/LICENSE.txt).
Output: website/static/img/mri/{axial,coronal,sagittal}.jpg - grids of N_SLICES slices per view
        website/static/img/mri/atlas.json                     - grid layout, slice positions, localizer

The NIfTI file is read with numpy only. Images use radiological convention: the patient's right
is on the viewer's left; anterior / superior are at the top.

Run:  python3 src/build_mri_atlas.py
"""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "mri" / "colin27_t1_1mm.nii.gz"
OUT = ROOT / "website" / "static" / "img" / "mri"
N_SLICES, COLS, TILE = 128, 16, 224


def load_nifti(path: Path):
    raw = gzip.open(path).read()
    if struct.unpack("<i", raw[:4])[0] != 348:
        raise ValueError("not a NIfTI-1 file")
    dim = struct.unpack("<8h", raw[40:56])
    datatype = struct.unpack("<h", raw[70:72])[0]
    vox_offset = int(struct.unpack("<f", raw[108:112])[0])
    origin = np.array(struct.unpack("<12f", raw[280:328])).reshape(3, 4)[:, 3]
    dtypes = {2: np.uint8, 4: "<i2", 8: "<i4", 16: "<f4", 64: "<f8", 512: "<u2"}
    shape = tuple(dim[1:4])
    data = np.frombuffer(raw, dtype=dtypes[datatype], count=int(np.prod(shape)), offset=vox_offset)
    return data.reshape(shape, order="F").astype(np.float32), origin   # axes: x (L->R), y (P->A), z (I->S)


def to_tile(img: np.ndarray, hi: float, crop: tuple) -> Image.Image:
    r0, r1, c0, c1 = crop
    img = np.clip(img[r0:r1, c0:c1] / hi, 0, 1) ** 0.9 * 255
    h, w = img.shape
    s = max(h, w)
    sq = np.zeros((s, s), dtype=np.float32)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return Image.fromarray(sq.astype(np.uint8), "L").resize((TILE, TILE), Image.LANCZOS)


def main() -> None:
    vol, origin = load_nifti(SRC)
    hi = float(np.percentile(vol[vol > 0], 99.6))
    head = vol > 0.12 * hi
    box = [np.where(head.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]

    planes = {
        "axial": (2, lambda k: np.flipud(vol[::-1, :, k].T)),       # rows: anterior at top
        "coronal": (1, lambda j: np.flipud(vol[::-1, j, :].T)),     # rows: superior at top
        "sagittal": (0, lambda i: np.flipud(vol[i, ::-1, :].T)),    # anterior on the left
    }
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"source": "Colin 27 (MNI), T1, 1 mm", "slices": N_SLICES, "cols": COLS, "tile": TILE, "planes": {}}
    for name, (ax, cut) in planes.items():
        first, last = int(box[ax][0]), int(box[ax][-1])
        span = last - first
        idx = np.linspace(first + 0.02 * span, last - 0.02 * span, N_SLICES).round().astype(int)
        # crop every slice of this view to the head's outline (union over the view) plus a margin
        fp = np.zeros_like(cut(first), dtype=bool)
        for i in range(first, last + 1):
            fp |= cut(i) > 0.12 * hi
        rr, cc = np.where(fp)
        m = int(0.04 * max(np.ptp(rr), np.ptp(cc)))
        crop = (max(0, rr.min() - m), min(fp.shape[0], rr.max() + m + 1),
                max(0, cc.min() - m), min(fp.shape[1], cc.max() + m + 1))
        rows = int(np.ceil(N_SLICES / COLS))
        sheet = Image.new("L", (COLS * TILE, rows * TILE))
        for n, i in enumerate(idx):
            sheet.paste(to_tile(cut(i), hi, crop), ((n % COLS) * TILE, (n // COLS) * TILE))
        sheet.save(OUT / f"{name}.jpg", quality=84, optimize=True, progressive=True)
        meta["planes"][name] = {"image": f"{name}.jpg", "mm": [int(round(i + origin[ax])) for i in idx],
                                "_crop": crop, "_idx": idx}
        print(f"{name}: voxels {idx[0]}-{idx[-1]} -> {OUT / (name + '.jpg')}")

    # localizer: where each slice lies on a mid slice of another view (fractions of that view's tile)
    X, Y, Z = vol.shape

    def frac(ref: str, line: int, along_rows: bool) -> float:
        r0, r1, c0, c1 = meta["planes"][ref]["_crop"]
        h, w = r1 - r0, c1 - c0
        side = max(h, w)
        if along_rows:
            return round((line - r0 + (side - h) // 2) / side, 4)
        return round((line - c0 + (side - w) // 2) / side, 4)

    refs = {  # view -> (reference view, horizontal line?, display row/column of voxel index i)
        "axial": ("sagittal", True, lambda i: Z - 1 - i),
        "coronal": ("sagittal", False, lambda i: Y - 1 - i),
        "sagittal": ("axial", False, lambda i: X - 1 - i),
    }
    for name, (ref, horiz, pos) in refs.items():
        pl = meta["planes"][name]
        # reference tile: midline sagittal slice, or an axial slice through the ventricles
        ref_idx = meta["planes"][ref]["_idx"]
        target = X // 2 if ref == "sagittal" else int(Z * 0.6)
        pl["localizer"] = {"ref": ref, "tile": int(np.argmin(np.abs(ref_idx - target))), "horizontal": horiz,
                           "pos": [frac(ref, pos(int(i)), horiz) for i in pl["_idx"]]}
    for pl in meta["planes"].values():
        del pl["_crop"], pl["_idx"]
    (OUT / "atlas.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
