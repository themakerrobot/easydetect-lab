# Apache-2.0
"""Classification in the lab: a folder a class in, a class a picture labelled,
a classifier trained, scored and run."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

COLOURS = {"blue": (255, 0, 0), "green": (0, 255, 0), "red": (0, 0, 255)}


def _picture(colour, seed: int) -> bytes:
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    img = rng.integers(0, 60, (60, 80, 3), dtype=np.uint8)
    x, y = int(rng.integers(0, 30)), int(rng.integers(0, 20))
    cv2.rectangle(img, (x, y), (x + 40, y + 30), colour, -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _folders_zip(per_class: int = 8) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, colour in COLOURS.items():
            for i in range(per_class):
                zf.writestr(f"colours/{name}/{i}.jpg", _picture(colour, i))
    return buffer.getvalue()


def _upload(client, per_class: int = 8) -> dict:
    r = client.post("/api/datasets", data={"name": "colours"},
                    files={"archive": ("c.zip", _folders_zip(per_class), "application/zip")})
    assert r.status_code == 200, r.text
    return r.json()


def test_a_zip_of_class_folders_becomes_a_classification_dataset(studio):
    client, _ = studio
    made = _upload(client)
    assert made["classes"] == ["blue", "green", "red"] and made["labelled"] == 24
    stats = client.get(f"/api/datasets/{made['id']}/stats").json()
    assert stats["task"] == "classify"
    assert [c["boxes"] for c in stats["per_class"]] == [8, 8, 8]
    assert client.get(f"/api/datasets/{made['id']}/labels/0").json()["cls"] == 0


def test_a_picture_class_is_set_and_cleared(studio):
    client, module = studio
    made = _upload(client)
    did = made["id"]
    assert client.post(f"/api/datasets/{did}/labels/0", json={"cls": 2}).status_code == 200
    assert client.get(f"/api/datasets/{did}/labels/0").json()["cls"] == 2
    assert client.post(f"/api/datasets/{did}/labels/0", json={"cls": 7}).status_code == 400
    client.post(f"/api/datasets/{did}/labels/0", json={"cls": None})
    assert client.get(f"/api/datasets/{did}/labels/0").json()["cls"] is None
    assert module.db.one("SELECT labelled FROM datasets WHERE id = ?", (did,))["labelled"] == 23


def test_pictures_go_in_with_a_class(studio):
    client, module = studio
    did = _upload(client)["id"]
    r = client.post("/api/datasets/images", data={"name": "x", "dataset_id": did, "cls": 1},
                    files=[("files", ("cam1.jpg", _picture((0, 255, 0), 99), "image/jpeg"))])
    assert r.status_code == 200, r.text
    stats = client.get(f"/api/datasets/{did}/stats").json()
    assert [c["boxes"] for c in stats["per_class"]] == [8, 9, 8]


def test_a_class_only_goes_with_a_classification_dataset(studio):
    client, _ = studio
    r = client.post("/api/datasets/images", data={"name": "boxes", "cls": 0},
                    files=[("files", ("a.jpg", _picture((0, 0, 255), 1), "image/jpeg"))])
    assert r.status_code == 400


def test_a_box_dataset_switches_to_classes_and_back(studio):
    client, module = studio
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for i in range(3):
            zf.writestr(f"images/{i}.jpg", _picture((0, 0, 255), i))
        zf.writestr("labels/0.txt", "0 0.5 0.5 0.1 0.1\n1 0.5 0.5 0.6 0.6\n")
        zf.writestr("labels/1.txt", "0 0.5 0.5 0.3 0.3\n")
        zf.writestr("data.yaml", "names: {0: cat, 1: dog}\ntrain: images\nval: images\n")
    archive = {"archive": ("p.zip", buffer.getvalue(), "application/zip")}
    did = client.post("/api/datasets", data={"name": "pets"}, files=archive).json()["id"]
    dry = client.post(f"/api/datasets/{did}/task", json={"task": "classify", "dry_run": True})
    assert dry.json()["classified"] == 2
    done = client.post(f"/api/datasets/{did}/task", json={"task": "classify"}).json()
    assert done["task"] == "classify"
    assert client.get(f"/api/datasets/{did}/labels/0").json()["cls"] == 1    # its largest box
    assert client.get(f"/api/datasets/{did}/labels/1").json()["cls"] == 0
    back = client.post(f"/api/datasets/{did}/task", json={"task": "detect"}).json()
    assert back["task"] == "detect"
    assert client.get(f"/api/datasets/{did}/labels/0").json()["boxes"] == []


def test_removing_a_class_takes_its_pictures_class_away(studio):
    client, _ = studio
    did = _upload(client, per_class=3)["id"]
    r = client.post(f"/api/datasets/{did}/classes/remove", json={"index": 0}).json()
    assert r["names"] == ["green", "red"]
    stats = client.get(f"/api/datasets/{did}/stats").json()
    assert [c["boxes"] for c in stats["per_class"]] == [3, 3] and len(stats["unlabelled"]) == 3


@pytest.fixture
def seed_classifier(studio, tmp_path):
    """A classifier .pt to start from (no download): trained a moment, from nothing."""
    pytest.importorskip("torch")
    pytest.importorskip("easydetect.cls_trainer")
    from easydetect.cls_trainer import train_classifier

    client, module = studio
    data = tmp_path / "seed"
    for name, colour in COLOURS.items():
        (data / name).mkdir(parents=True)
        for i in range(6):
            (data / name / f"{i}.jpg").write_bytes(_picture(colour, i))
    best = train_classifier(data, module.RUNS / "seed", init="none", epochs=1, imgsz=64,
                            batch=8, workers=0, device="cpu", log=lambda *a, **k: None)
    return best


def test_a_classifier_trains_scores_and_runs(studio, seed_classifier, monkeypatch):
    client, module = studio
    monkeypatch.setenv("EASYDETECT_WORKERS", "0")
    did = _upload(client)["id"]
    r = client.post("/api/jobs", json={"dataset_id": did, "model": str(seed_classifier),
                                       "epochs": 2, "batch": 8, "imgsz": 64, "device": "cpu",
                                       "int8": True})
    assert r.status_code == 200, r.text
    job = module.db.one("SELECT * FROM jobs WHERE id = ?", (r.json()["id"],))
    module.worker._run_one(job)
    job = module.db.one("SELECT * FROM jobs WHERE id = ?", (job["id"],))
    assert job["status"] == "done", (job["detail"], job.get("log_tail"))
    run = Path(job["run_dir"])
    assert (run / "weights" / "best.pt").exists() and (run / "results.csv").exists()
    assert {"best.onnx", "best-int8.onnx", "best.xml"} <= {p.name for p in
                                                            (run / "openvino").iterdir()}
    rows = module.db.query("SELECT * FROM epochs WHERE job_id = ?", (job["id"],))
    assert [r["epoch"] for r in rows] == [1, 2] and rows[-1]["map50_95"] is not None
    assert 0 <= job["best_map"] <= 1
    assert module._run_task(run) == "classify" and job["task"] == "classify"

    # scored on the held-out fifth
    ev = client.post(f"/api/jobs/{job['id']}/evaluate", json={})
    assert ev.status_code == 200, ev.text
    ejob = module.db.one("SELECT * FROM jobs WHERE id = ?", (ev.json()["id"],))
    module.worker._run_one(ejob)
    ejob = module.db.one("SELECT * FROM jobs WHERE id = ?", (ejob["id"],))
    assert ejob["status"] == "done", ejob["detail"]
    report = json.loads((run / "eval" / "report.json").read_text(encoding="utf-8"))
    assert report["task"] == "classify" and len(report["images"]) == 6
    # each leads back to its picture in the dataset, whose class is the truth it was scored on
    files = {f["name"]: f["cls"] for f in client.get(f"/api/datasets/{did}").json()["files"]}
    names = client.get(f"/api/datasets/{did}").json()["classes"]
    assert all(names[files[card["name"]]] == card["truth"] for card in report["images"])
    assert {c["name"] for c in report["per_class"]} == set(COLOURS)

    # one picture, as the page tries it, and a webcam frame
    picture = ("p.jpg", _picture((0, 0, 255), 3), "image/jpeg")
    one = client.post(f"/api/jobs/{job['id']}/predict", files={"image": picture})
    assert one.status_code == 200 and one.headers["content-type"] == "image/jpeg"
    said = json.loads(one.headers["x-detections"])
    assert said[0]["name"] in COLOURS
    frame = client.post("/api/preview", data={"model": str(run / "openvino" / "best.onnx")},
                        files={"image": picture})
    assert frame.status_code == 200, frame.text

    # the files to take away
    assert client.get(f"/api/jobs/{job['id']}/download/onnx").status_code == 200
    assert client.get(f"/api/jobs/{job['id']}/download/model").status_code == 200
    card = client.get(f"/api/jobs/{job['id']}/modelcard")
    assert card.status_code == 200 and "Classifier(" in card.text

    # a run over the dataset, one class a picture
    p = client.post("/api/predict", data={"model": str(run / "openvino" / "best.onnx"),
                                          "dataset_id": did})
    pjob = module.db.one("SELECT * FROM jobs WHERE id = ?", (p.json()["id"],))
    module.worker._run_one(pjob)
    pjob = module.db.one("SELECT * FROM jobs WHERE id = ?", (pjob["id"],))
    assert pjob["status"] == "done", pjob["detail"]
    records = json.loads((Path(pjob["run_dir"]) / "results.json").read_text(encoding="utf-8"))
    assert len(records) == 24 and records[0]["classes"][0]["name"] in COLOURS
    listed = client.get(f"/api/jobs/{pjob['id']}/predictions").json()
    assert listed["total"] == 24 and sum(listed["per_class"].values()) == 24
    assert listed["files"][0]["class"] in COLOURS

    # and it names the pictures of a dataset that has none yet
    client.post(f"/api/datasets/{did}/labels/0", json={"cls": None})
    a = client.post(f"/api/datasets/{did}/autolabel/0",
                    json={"model": str(run / "openvino" / "best.onnx")})
    assert a.status_code == 200 and a.json()["name"] in COLOURS
