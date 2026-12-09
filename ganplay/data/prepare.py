"""Turn a raw image folder into a training-ready .zip (same layout as NVIDIA's dataset_tool.py).

    raw/                          ->  datasets/mydata-256.zip
      cat/ a.jpg b.png ...              00000/img00000000.png
      dog/ c.jpg ...                    ...
                                        dataset.json  {"labels": [[name, class_id], ...]}  (if --labels subdirs)

Because the format matches, the zip also works with the official repos in third_party/.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
from tqdm import tqdm

from .dataset import IMG_EXT, center_crop_resize


def _resize(img: Image.Image, res: int, mode: str) -> Image.Image:
    if mode == "center-crop":
        return center_crop_resize(img, res)
    if mode == "stretch":
        return img.resize((res, res), Image.LANCZOS)
    if mode == "pad":  # letterbox onto black
        w, h = img.size
        s = max(w, h)
        canvas = Image.new(img.mode, (s, s))
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        return canvas.resize((res, res), Image.LANCZOS)
    raise ValueError(f"unknown resize mode {mode}")


def prepare(src: str, dest: str, resolution: int, mode: str = "center-crop", labels: str = "none",
            max_images: int | None = None, channels: int = 3, workers: int = 8, split_file: str | None = None,
            split: str = "train"):
    class_names = None
    if split_file:  # only the images of one split (see ganplay/data/split.py)
        from .split import load_split
        rel, class_names = load_split(split_file, split)
        files = [os.path.join(src, r) for r in rel]
        if labels != "subdirs":
            class_names = None
    else:
        files = sorted(os.path.join(root, f) for root, _, fs in os.walk(src) for f in fs
                       if os.path.splitext(f)[1].lower() in IMG_EXT)
    if not files:
        raise ValueError(f"No images in {src}")
    if max_images:
        files = files[:max_images]

    if labels == "subdirs" and class_names is None:
        class_names = sorted({os.path.relpath(f, src).replace("\\", "/").split("/")[0] for f in files})
    if labels == "subdirs" and len(class_names) < 2:
        raise ValueError("--labels subdirs needs images grouped into >=2 sub-folders")

    def load(path):
        try:
            img = Image.open(path)
            img = img.convert("RGB" if channels == 3 else "L")
            img = _resize(img, resolution, mode)
            buf = io.BytesIO()
            img.save(buf, format="png", compress_level=1)
            return buf.getvalue()
        except Exception as e:  # skip unreadable files instead of crashing a long job
            print(f"  skip {path}: {e}")
            return None

    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    out_labels = []
    idx = 0
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zf, ThreadPoolExecutor(workers) as pool:
        for path, data in tqdm(zip(files, pool.map(load, files)), total=len(files), desc="prepare"):
            if data is None:
                continue
            name = f"{idx // 1000:05d}/img{idx:08d}.png"
            zf.writestr(name, data)
            if class_names is not None:
                cls = os.path.relpath(path, src).replace("\\", "/").split("/")[0]
                out_labels.append([name, class_names.index(cls)])
            idx += 1
        meta = {"labels": out_labels or None}
        if class_names:
            meta["class_names"] = class_names
        if split_file:
            meta["split"] = dict(file=os.path.abspath(split_file), name=split)
        zf.writestr("dataset.json", json.dumps(meta))
    print(f"wrote {idx} images @ {resolution}px -> {dest}" + (f" ({len(class_names)} classes)" if class_names else ""))
    return dest
