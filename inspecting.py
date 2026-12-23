# Apache-2.0
"""Defect inspection from good pictures only: the /inspect page's side of it.

A product is a folder, ``inspect/<id>/``: ``good/`` holds its good pictures,
``best.npz`` what was learnt from them, ``product.json`` its name. Learning
takes a minute or two and runs in this process, one product at a time."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

from easydetect.utils.imageio import imread
from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from labeling import IMG_SUFFIXES

#: input sizes the page offers: larger finds smaller defects and takes longer
SIZES = (224, 448, 672)
#: too few good pictures say little about what good is
LEAST = 5
NEEDS = "0.8.11"


class Products:
    """The products under one folder, and what is being learnt."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._learning: dict[int, dict] = {}        # id -> {"done", "total"} or {"error"}
        self._busy = threading.Lock()               # one at a time
        self._loaded: dict[int, tuple[float, object]] = {}
        self._using = threading.Lock()
        self._live: tuple[int, float, object] | None = None    # the webcam's

    # ---- folders

    def folder(self, product: int) -> Path:
        folder = self.root / str(int(product))
        if not (folder / "product.json").is_file():
            raise HTTPException(404, "그런 제품이 없어요")
        return folder

    def ids(self) -> list[int]:
        if not self.root.is_dir():
            return []
        return sorted(int(d.name) for d in self.root.iterdir()
                      if d.name.isdigit() and (d / "product.json").is_file())

    def create(self, name: str) -> int:
        self.root.mkdir(parents=True, exist_ok=True)
        taken = [int(d.name) for d in self.root.iterdir() if d.name.isdigit()]
        product = max(taken, default=0) + 1
        (self.root / str(product) / "good").mkdir(parents=True)
        self.rename(product, name)
        return product

    def rename(self, product: int, name: str) -> None:
        (self.root / str(product) / "product.json").write_text(
            json.dumps({"name": name}, ensure_ascii=False), encoding="utf-8")

    def pictures(self, product: int) -> list[Path]:
        good = self.folder(product) / "good"
        return sorted((p for p in good.iterdir() if p.suffix.lower() in IMG_SUFFIXES),
                      key=lambda p: (p.stat().st_mtime, p.name)) if good.is_dir() else []

    def describe(self, product: int) -> dict:
        folder = self.folder(product)
        pictures = self.pictures(product)
        name = json.loads((folder / "product.json").read_text(encoding="utf-8"))["name"]
        out = {"id": product, "good": len(pictures), "learnt": None,
               "name": name, "file": file_name(name),
               "learning": self._learning.get(product)}
        model = folder / "best.npz"
        if model.is_file():
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            # pictures added or removed since: worth learning again
            out["learnt"] = {**info, "stale": sorted(info["files"]) != sorted(
                p.name for p in pictures)}
            del out["learnt"]["files"]
        return out

    # ---- learning

    def learn(self, product: int, imgsz: int, area: list[float] | None = None) -> None:
        pictures = self.pictures(product)
        if len(pictures) < LEAST:
            raise HTTPException(400, f"정상 사진이 {LEAST}장은 있어야 해요 "
                                     f"(지금 {len(pictures)}장)")
        if imgsz not in SIZES:
            raise HTTPException(400, f"입력 크기는 {', '.join(map(str, SIZES))} 중 하나예요")
        _inspector()
        if not self._busy.acquire(blocking=False):
            raise HTTPException(409, "다른 제품을 배우는 중이에요. 끝난 뒤 다시 눌러 주세요")
        self._learning[product] = {"done": 0, "total": len(pictures)}
        threading.Thread(target=self._learn, args=(product, pictures, imgsz, area),
                         daemon=True).start()

    def _learn(self, product: int, pictures: list[Path], imgsz: int,
               area: list[float] | None) -> None:
        folder, state = self.root / str(product), self._learning[product]
        started = time.time()
        try:
            inspector = _inspector()(verbose=False)
            made = inspector.train([str(p) for p in pictures], imgsz=imgsz, area=area,
                                   project=folder, name="new",
                                   on_progress=lambda i, n: state.update(done=i, total=n))
            info = {"pictures": len(pictures), "imgsz": imgsz, "area": area, "when": time.time(),
                    "seconds": round(time.time() - started, 1), "files": [p.name for p in pictures]}
            (folder / "info.json").write_text(json.dumps(info, ensure_ascii=False),
                                              encoding="utf-8")
            Path(made).replace(folder / "best.npz")
            self._learning.pop(product, None)
        except Exception as exc:                        # noqa: BLE001  (said on the page)
            self._learning[product] = {"error": str(exc)}
        finally:
            shutil.rmtree(folder / "new", ignore_errors=True)
            self._busy.release()

    # ---- looking

    def check(self, product: int, frame, strict: float, live: bool = False):
        """The result for one picture; ``strict`` over 1 calls more of them NG.
        ``live``: a webcam's, averaged with the looks just before while nothing moves."""
        path = self.folder(product) / "best.npz"
        if not path.is_file():
            raise HTTPException(400, "먼저 정상 사진을 배우게 해 주세요")
        with self._using:
            stamp = path.stat().st_mtime
            if self._loaded.get(product, (None, None))[0] != stamp:
                self._loaded = {product: (stamp, _inspector()(path, verbose=False))}
            inspector = self._loaded[product][1]
            result = inspector(frame)[0]
            if live:
                if self._live is None or self._live[:2] != (product, stamp):
                    from easydetect import Steady

                    self._live = (product, stamp, Steady())
                result = self._live[2](result)
        result.heat = result.heat * strict
        return result

    def delete(self, product: int) -> None:
        folder = self.folder(product)
        if "done" in (self._learning.get(product) or {}):
            raise HTTPException(409, "배우는 중이에요. 끝난 뒤 지워 주세요")
        self._learning.pop(product, None)
        self._loaded.pop(product, None)
        shutil.rmtree(folder)


def file_name(name: str) -> str:
    """A product's name as its file's: what a folder or a line of code cannot take, out."""
    return re.sub(r'[\\/:*?"<>|]+', "_", name) + ".npz"


def _inspector():
    try:
        from easydetect import Inspector
    except ImportError as exc:
        raise HTTPException(503, f"easydetect {NEEDS} 이상이 필요해요: "
                                 "pip install -U easydetect") from exc
    return Inspector


def router(products: Products, decode, save, unique, thumbnail) -> APIRouter:
    """The routes, on the lab's own helpers for uploads and small pictures."""
    api = APIRouter(prefix="/api/inspect")

    @api.get("")
    def every():
        return [products.describe(i) for i in products.ids()]

    @api.post("")
    def new(name: str = Form("")):
        name = re.sub(r"\s+", " ", name).strip()[:60]
        return products.describe(products.create(name or f"제품 {len(products.ids()) + 1}"))

    @api.get("/{product}")
    def one(product: int):
        return {**products.describe(product),
                "files": [p.name for p in products.pictures(product)]}

    @api.post("/{product}/name")
    def rename(product: int, name: str = Form("")):
        products.folder(product)
        name = re.sub(r"\s+", " ", name).strip()[:60]
        if not name:
            raise HTTPException(400, "이름을 적어 주세요")
        products.rename(product, name)
        return products.describe(product)

    @api.delete("/{product}")
    def remove(product: int):
        products.delete(product)
        return {"ok": True}

    @api.post("/{product}/good")
    def add(product: int, files: list[UploadFile] = None):
        good, added = products.folder(product) / "good", 0
        good.mkdir(exist_ok=True)
        for upload in files or []:
            if Path(upload.filename or "").suffix.lower() not in IMG_SUFFIXES:
                continue
            path = unique(good / Path(upload.filename).name)
            save(upload, path)
            if imread(path) is None:
                path.unlink()
                continue
            added += 1
        if not added:
            raise HTTPException(400, "읽을 수 있는 이미지 파일이 하나도 없어요")
        return {**products.describe(product), "added": added}

    def picture(product: int, name: str) -> Path:
        path = products.folder(product) / "good" / Path(name).name
        if not path.is_file():
            raise HTTPException(404, "그런 이미지가 없어요")
        return path

    @api.get("/{product}/good/{name}")
    def small(product: int, name: str, w: int = 240):
        path = picture(product, name)
        if w > 240:                                     # the one being framed, as it is
            return FileResponse(path)
        data = thumbnail(str(path), path.stat().st_mtime_ns, 240)
        if data is None:
            return FileResponse(path)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @api.delete("/{product}/good/{name}")
    def drop(product: int, name: str):
        with contextlib.suppress(FileNotFoundError):
            picture(product, name).unlink()
        return products.describe(product)

    @api.post("/{product}/learn")
    def learn(product: int, imgsz: int = Form(448), area: str = Form("")):
        """``area``: the part to look at, "x1,y1,x2,y2", each a share of the picture."""
        try:
            part = [min(max(float(v), 0.0), 1.0) for v in area.split(",")] if area else None
            if part and not (len(part) == 4 and part[2] - part[0] > 0.02
                             and part[3] - part[1] > 0.02):
                raise ValueError
        except ValueError:
            raise HTTPException(400, "볼 부분을 읽지 못했어요") from None
        products.learn(product, imgsz, part)
        return products.describe(product)

    def in_range(strict: float) -> None:
        if not 0.2 <= strict <= 5:
            raise HTTPException(400, "엄격함은 0.2에서 5 사이예요")

    @api.post("/{product}/check")
    def check(product: int, image: UploadFile = None, strict: float = Form(1.0),
              live: bool = Form(False)):
        import cv2

        started = time.perf_counter()
        frame = decode(image)
        in_range(strict)
        try:
            result = products.check(product, frame, strict, live)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, str(exc)) from exc
        ms = (time.perf_counter() - started) * 1000
        drawn = result.plot(label=False)
        k = 1280 / max(drawn.shape[:2])
        if k < 1:
            drawn = cv2.resize(drawn, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise HTTPException(500, "결과 이미지를 만들지 못했어요")
        return Response(data.tobytes(), media_type="image/jpeg", headers={
            "X-Result": json.dumps({**result.summary(), "ms": round(ms)})})

    @api.get("/{product}/download")
    def download(product: int, strict: float = 1.0):
        """What was learnt, with the strictness set on the page in its limit."""
        in_range(strict)
        path = products.folder(product) / "best.npz"
        if not path.is_file():
            raise HTTPException(404, "아직 배운 것이 없어요")
        name = file_name(products.describe(product)["name"])
        if strict == 1:
            return FileResponse(path, filename=name)
        with tempfile.TemporaryDirectory() as folder:
            inspector = _inspector()(path, verbose=False)
            inspector.limit /= strict
            data = inspector.save(Path(folder) / "best.npz").read_bytes()
        return Response(data, media_type="application/octet-stream", headers={
            "Content-Disposition": f"attachment; filename*=utf-8''{quote(name)}"})

    return api
