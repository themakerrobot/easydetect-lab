# Apache-2.0
"""The small pictures and the pages of them that the lists and grids show."""

from __future__ import annotations

import cv2
import numpy as np
from test_app import upload
from test_classify import _upload as upload_classes


def _jpeg(width: int, height: int) -> bytes:
    ok, data = cv2.imencode(".jpg", np.full((height, width, 3), 90, np.uint8))
    assert ok
    return data.tobytes()


def _shape(data: bytes) -> tuple:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]


def test_a_small_picture_keeps_its_shape_and_is_not_sent_twice(studio):
    client, _ = studio
    big, tiny = _jpeg(800, 400), _jpeg(60, 40)
    upload(client, {"images/a.jpg": big, "images/b.jpg": tiny})
    url = "/api/datasets/1/image/0"
    assert client.get(url).content == big                    # without ?w=, the file itself
    small = client.get(url, params={"w": 200, "name": "a.jpg"})
    assert small.headers["content-type"] == "image/jpeg" and _shape(small.content) == (100, 200)
    again = client.get(url, params={"w": 200}, headers={"If-None-Match": small.headers["etag"]})
    assert again.status_code == 304 and not again.content
    assert _shape(client.get("/api/datasets/1/image/1", params={"w": 200}).content) == (40, 60)
    assert _shape(client.get(url, params={"w": 1}).content)[1] == 32          # never less
    assert client.get(url, params={"w": 200, "name": "other.jpg"}).status_code == 409
    assert client.get("/api/datasets/1/image/9", params={"w": 200}).status_code == 404


def test_a_picture_opencv_cannot_read_is_sent_as_it_is(studio):
    client, module = studio
    upload(client, {"images/a.jpg": _jpeg(80, 40)})
    path = module._images(module._dataset(1))[0]
    path.write_bytes(b"not a picture")
    got = client.get("/api/datasets/1/image/0", params={"w": 64})
    assert got.status_code == 200 and got.content == b"not a picture"


def test_pages_of_pictures_carry_what_is_on_them(studio):
    client, _ = studio
    upload(client, {f"images/p{i}.jpg": _jpeg(60, 40) for i in range(5)})
    client.post("/api/datasets/1/classes", json={"names": ["cup"]})
    box = {"cls": 0, "cx": .5, "cy": .5, "w": .2, "h": .4}
    client.post("/api/datasets/1/labels/3", json={"boxes": [box]})
    client.post("/api/datasets/1/labels/4", json={"boxes": []})
    page = client.get("/api/datasets/1/pictures", params={"offset": 3, "limit": 9}).json()
    assert page["total"] == 5 and [p["index"] for p in page["pictures"]] == [3, 4]
    assert page["pictures"][0]["boxes"] == [box] and page["pictures"][1]["labelled"]
    # a set's face: the pictures with something on them, when there are any
    face = client.get("/api/datasets/1/pictures", params={"limit": 4, "spread": 1}).json()
    assert [p["index"] for p in face["pictures"]] == [3]


def test_the_face_of_a_classification_set_spans_its_classes(studio):
    client, _ = studio
    did = upload_classes(client)["id"]
    face = client.get(f"/api/datasets/{did}/pictures", params={"limit": 3, "spread": 1}).json()
    assert len({p["cls"] for p in face["pictures"]}) == 3
    assert all(p["boxes"] == [] for p in face["pictures"])


def test_a_set_that_names_only_its_training_pictures_still_gets_some_held_out(studio):
    client, module = studio
    files = {f"train/images/p{i}.jpg": _jpeg(60, 40) for i in range(8)}
    files |= {f"train/labels/p{i}.txt": b"0 0.5 0.5 0.2 0.2" for i in range(8)}
    files |= {"test/images/t.jpg": _jpeg(60, 40), "test/labels/t.txt": b"0 0.5 0.5 0.2 0.2"}
    files["data.yaml"] = b"names: [cup]\ntrain: train/images\ntest: test/images\n"
    upload(client, files)
    assert client.post("/api/jobs", json={"dataset_id": 1, "val_ratio": 0.25}).status_code == 200
    root = module.Path(module._dataset(1)["path"])
    train, val = ((root / name).read_text(encoding="utf-8").splitlines()
                  for name in ("train.txt", "val.txt"))
    assert len(train) == 6 and len(val) == 2 and not set(train) & set(val)
    assert not any("test" in module.Path(f).parts for f in train + val)
