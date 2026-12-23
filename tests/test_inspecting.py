# Apache-2.0
"""Inspection from good pictures only: the /inspect page and its API."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import pytest


@pytest.fixture
def inspecting(studio, monkeypatch):
    """The lab, with each patch's mean colour in place of the real network."""
    easydetect = pytest.importorskip("easydetect")
    if not hasattr(easydetect, "Inspector"):
        pytest.skip("easydetect without Inspector")

    def network(self):
        def run(x):
            rows, cols = x.shape[2] // 14, x.shape[3] // 14
            means = x[0].reshape(3, rows, 14, cols, 14).mean((2, 4)).transpose(1, 2, 0) - 0.3
            out = np.zeros((rows, cols, 384), np.float32)
            out[..., :3] = means
            return [out / np.linalg.norm(out, axis=-1, keepdims=True).clip(1e-6), out]
        return run

    monkeypatch.setattr(easydetect.Inspector, "_network", network)
    return studio[0]


def picture(seed: int, bad: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.clip(np.full((240, 320, 3), (60, 170, 60)) + rng.normal(0, 6, (240, 320, 3)), 0, 255)
    img = img.astype(np.uint8)
    if bad:
        img[80:120, 150:210] = (30, 30, 220)
    return cv2.imencode(".png", img)[1].tobytes()


def files(count: int) -> list:
    return [("files", (f"{i}.png", picture(i), "image/png")) for i in range(count)]


def learnt(client, count: int = 8) -> int:
    product = client.post("/api/inspect", data={"name": "기판"}).json()["id"]
    assert client.post(f"/api/inspect/{product}/good", files=files(count)).json()["added"] == count
    assert client.post(f"/api/inspect/{product}/learn", data={"imgsz": 224}).status_code == 200
    for _ in range(200):
        state = client.get(f"/api/inspect/{product}").json()
        if not state["learning"]:
            return product
        assert "error" not in state["learning"], state
        time.sleep(0.05)
    raise AssertionError("still learning")


def test_learns_good_ones_and_finds_the_odd_one(inspecting):
    client = inspecting
    product = learnt(client)
    state = client.get(f"/api/inspect/{product}").json()
    assert state["name"] == "기판" and state["learnt"]["pictures"] == 8
    assert not state["learnt"]["stale"]

    def look(data, **form):
        r = client.post(f"/api/inspect/{product}/check", data=form,
                        files={"image": ("a.png", data, "image/png")})
        assert r.status_code == 200, r.text
        assert cv2.imdecode(np.frombuffer(r.content, np.uint8), 1) is not None
        return json.loads(r.headers["x-result"])

    good, bad = look(picture(50)), look(picture(51, bad=True))
    assert good["ok"] and not bad["ok"] and bad["regions"]
    assert look(picture(51, bad=True), strict=1.5)["score"] == pytest.approx(
        1.5 * bad["score"], rel=0.01)
    # a webcam's: a product just put down is not judged until it lies still
    assert not look(picture(50), live=True)["moving"]
    assert look(picture(51, bad=True), live=True)["moving"]
    still = look(picture(51, bad=True), live=True)
    assert not still["moving"] and not still["ok"]
    got = client.get(f"/api/inspect/{product}/download")
    assert got.status_code == 200 and got.content[:2] == b"PK"


def test_a_picture_added_later_asks_to_learn_again(inspecting):
    client = inspecting
    product = learnt(client)
    client.post(f"/api/inspect/{product}/good",
                files=[("files", ("new.png", picture(70), "image/png"))])
    assert client.get(f"/api/inspect/{product}").json()["learnt"]["stale"]
    small = client.get(f"/api/inspect/{product}/good/new.png")
    assert small.headers["content-type"] == "image/jpeg"
    client.delete(f"/api/inspect/{product}/good/new.png")
    assert not client.get(f"/api/inspect/{product}").json()["learnt"]["stale"]


def test_the_file_holds_the_strictness_and_the_name(inspecting, tmp_path):
    from easydetect import Inspector

    client = inspecting
    product = learnt(client)
    assert client.post(f"/api/inspect/{product}/name", data={"name": " "}).status_code == 400
    named = client.post(f"/api/inspect/{product}/name", data={"name": '기판 A/"2"'}).json()
    assert named["name"] == '기판 A/"2"' and named["file"] == "기판 A_2_.npz"
    limits = []
    for strict in (1, 1.25):
        got = client.get(f"/api/inspect/{product}/download?strict={strict}")
        assert got.status_code == 200 and "npz" in got.headers["content-disposition"]
        (tmp_path / "x.npz").write_bytes(got.content)
        limits.append(Inspector(tmp_path / "x.npz", verbose=False).limit)
    assert limits[1] == pytest.approx(limits[0] / 1.25)
    assert client.get(f"/api/inspect/{product}/download?strict=9").status_code == 400


def test_what_cannot_be_done_is_said(inspecting):
    client = inspecting
    assert client.get("/inspect").status_code == 200
    product = client.post("/api/inspect", data={"name": ""}).json()["id"]
    assert client.post(f"/api/inspect/{product}/learn", data={"imgsz": 224}).status_code == 400
    assert client.post(f"/api/inspect/{product}/check",
                       files={"image": ("a.png", picture(1), "image/png")}).status_code == 400
    assert client.post(f"/api/inspect/{product}/good",
                       files=[("files", ("a.png", b"no", "image/png"))]).status_code == 400
    assert client.get("/api/inspect/99").status_code == 404
    assert client.get(f"/api/inspect/{product}/good/..%2Fproduct.json").status_code == 404
    assert client.delete(f"/api/inspect/{product}").json() == {"ok": True}
    assert client.get("/api/inspect").json() == []
