"""
Unit and integration tests for the Floor Plan AI pipeline integration.
"""

import numpy as np
import pytest

import floorplan_tab
import fp_pipeline as fp
from calculations import calculate_project_result, estimate_construction_volumes


def test_estimate_construction_volumes_scales_with_floors():
    one = estimate_construction_volumes(200.0, num_floors=1)
    five = estimate_construction_volumes(200.0, num_floors=5)
    assert one["built_up_area_m2"] == pytest.approx(200.0)
    assert five["built_up_area_m2"] == pytest.approx(1000.0)
    assert five["concrete_volume_m3"] == pytest.approx(one["concrete_volume_m3"] * 5)
    assert five["plaster_volume_m3"] == pytest.approx(one["plaster_volume_m3"] * 5)
    with pytest.raises(ValueError):
        estimate_construction_volumes(200.0, num_floors=0)


def test_calibration_factor_is_updated():
    assert floorplan_tab.CALIBRATION == pytest.approx(1.5)


def test_floorplan_dimension_parsing_and_area():
    cands = fp.parse_dim("12'0\" x 10'0\"")
    assert cands
    assert fp.area_sqft(cands[0]) == pytest.approx(120.0)


def test_summarise_counts_blue_boxes_and_identical_rooms():
    items = [
        {"box": [0, 0, 10, 10], "reading": {"kind": "ft", "L": 10.0, "W": 10.0, "raw": "10'0\" x 10'0\""},
         "class": "room", "name": "BEDROOM", "kw": "BEDROOM", "check": ""},
        {"box": [20, 0, 30, 10], "reading": {"kind": "ft", "L": 10.0, "W": 10.0, "raw": "10'0\" x 10'0\""},
         "class": "room", "name": "BEDROOM", "kw": "BEDROOM", "check": ""},
        {"box": [0, 20, 10, 30], "reading": {"kind": "ft", "L": 18.0, "W": 10.0, "raw": "18'0\" x 10'0\""},
         "class": "other", "name": "LOBBY", "kw": "LOBBY", "check": ""},
        {"box": [20, 20, 30, 30], "reading": {"kind": "ft", "L": 4.0, "W": 3.0, "raw": "4'0\" x 3'0\""},
         "class": "unnamed", "name": None, "kw": None, "check": ""},
        {"box": [40, 20, 50, 30], "reading": None, "class": "unnamed", "name": None, "kw": None, "check": ""},
    ]
    rooms = fp.summarise(items)
    assert len(rooms) == 4
    assert sum(r["area_sqft"] for r in rooms) == pytest.approx(392.0)
    assert rooms[3]["name"] == "Area (4'0\" x 3'0\")"


def test_analyze_floorplan_uses_1_5_calibration_and_feeds_rainwater_calc(monkeypatch):
    # Create a dummy blank BGR image
    img = np.full((200, 200, 3), 255, dtype=np.uint8)

    class DummyBoxes:
        def __init__(self):
            import torch
            self.xyxy = torch.tensor([[10.0, 10.0, 100.0, 40.0]])

    class DummyResult:
        def __init__(self):
            self.boxes = DummyBoxes()

    class DummyModel:
        def predict(self, *args, **kwargs):
            return [DummyResult()]

    monkeypatch.setattr(
        fp,
        "run_plan",
        lambda img_bgr, boxes, mode="pipeline": [
            {
                "box": [10.0, 10.0, 100.0, 40.0],
                "reading": {"kind": "ft", "L": 10.0, "W": 10.0, "raw": "10'0\" x 10'0\""},
                "class": "room",
                "name": "BEDROOM",
                "kw": "BEDROOM",
                "check": "feet=metres OK",
            }
        ],
    )

    res = floorplan_tab.analyze(img, model=DummyModel())
    assert res["room_sum_sqft"] == pytest.approx(100.0)
    assert res["estimated_sqft"] == pytest.approx(150.0)
    assert res["estimated_sqm"] == pytest.approx(150.0 * fp.SQM_PER_SQFT)

    water_res = calculate_project_result(
        image_area_m2=res["estimated_sqm"],
        rooftop_percentage=100.0,
        rainfall_mm=2000.0,
        runoff_coefficient=0.8,
        concrete_volume_m3=50.0,
        plaster_volume_m3=20.0,
        curing_days=7,
    )
    assert water_res["rooftop_area_m2"] == pytest.approx(res["estimated_sqm"])
    assert water_res["harvested_water_litres"] == pytest.approx(res["estimated_sqm"] * 2000.0 * 0.8)


def test_read_box_fast_consensus_skips_extra_tesseract(monkeypatch):
    img = np.full((120, 300, 3), 255, dtype=np.uint8)
    tess_calls = []

    monkeypatch.setattr(fp, "ocr_rapid", lambda crop: [([[0, 0], [10, 0], [10, 10], [0, 10]], "12'0\" x 10'0\"", 0.99)])

    def fake_tess(gray, psm):
        tess_calls.append(psm)
        return "12'0\" x 10'0\""

    monkeypatch.setattr(fp, "ocr_tess", fake_tess)
    readings = fp.read_box(img, [10, 10, 200, 50], fast=True)
    # 2 RapidOCR calls + only 1 Tesseract call on unanimous consensus
    assert len(readings) == 3
    assert len(tess_calls) == 1
    voted = fp.vote(readings)
    assert voted is not None
    assert fp.area_sqft(voted) == pytest.approx(120.0)


def test_read_box_fast_disagreement_falls_back_to_all_passes(monkeypatch):
    img = np.full((120, 300, 3), 255, dtype=np.uint8)
    tess_calls = []

    monkeypatch.setattr(fp, "ocr_rapid", lambda crop: [([[0, 0], [10, 0], [10, 10], [0, 10]], "12'0\" x 10'0\"", 0.99)])

    def fake_tess(gray, psm):
        tess_calls.append(psm)
        return "11'0\" x 10'0\""

    monkeypatch.setattr(fp, "ocr_tess", fake_tess)
    readings = fp.read_box(img, [10, 10, 200, 50], fast=True)
    # Disagreement triggers full 8-pass fallback (2 rapid + 6 tesseract)
    assert len(readings) == 8
    assert len(tess_calls) == 6


def test_run_plan_batches_rapid_and_skips_tesseract_on_explicit_consensus(monkeypatch):
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(fp, "page_names", lambda im: [])

    batch_calls = []

    def fake_batch(crops, scale):
        batch_calls.append((len(crops), scale))
        return ["12'0\" x 10'0\"" for _ in crops]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Tesseract should not run when batched RapidOCR reaches explicit consensus")

    monkeypatch.setattr(fp, "_batch_rapid_crops", fake_batch)
    monkeypatch.setattr(fp, "ocr_tess", fail_if_called)

    boxes = [[10, 10, 150, 40], [10, 80, 150, 110], [10, 150, 150, 180]]
    items = fp.run_plan(img, boxes, mode="pipeline")
    assert len(items) == 3
    assert batch_calls == [(3, 3), (3, 4)]
    assert all(it["reading"] is not None and fp.area_sqft(it["reading"]) == pytest.approx(120.0) for it in items)


def test_recover_unparsed_box_recovers_two_line_dimension_without_stealing_neighbor(monkeypatch):
    # Simulate top line "3'0\"X" sitting right above box "5'11\"", and a neighbor box far below
    img = np.full((220, 220, 3), 255, dtype=np.uint8)
    boxes = [
        [40, 60, 120, 90],    # idx 0: clipped bottom line (5'11")
        [40, 140, 120, 170],  # idx 1: neighbor box below
    ]

    def fake_rapid(crop):
        # Return full 2-line text only when crop expands upward (height > 45px)
        if crop.shape[0] > 180:
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "3'0\"X | 5'11\"", 0.95)]
        return [([[0, 0], [10, 0], [10, 10], [0, 10]], "5'11\"", 0.95)]

    monkeypatch.setattr(fp, "ocr_rapid", fake_rapid)
    monkeypatch.setattr(fp, "ocr_tess", lambda g, psm: "")

    reading, _ = fp._recover_unparsed_box(img, 0, boxes)
    assert reading is not None
    assert fp.area_sqft(reading) == pytest.approx(3.0 * (5.0 + 11.0 / 12.0), rel=1e-3)


def test_predict_boxes_tiles_huge_images_and_merges_overlaps():
    img = np.full((2000, 2000, 3), 255, dtype=np.uint8)

    class DummyBoxes:
        def __init__(self, xyxy, conf):
            import torch
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.conf = torch.tensor(conf, dtype=torch.float32)

    class DummyRes:
        def __init__(self, xyxy, conf):
            self.boxes = DummyBoxes(xyxy, conf)

    class TiledDummyModel:
        def __init__(self):
            self.calls = 0

        def predict(self, crop, conf=0.16, imgsz=1280, verbose=False):
            self.calls += 1
            if self.calls == 1:
                # Full image finds one box
                return [DummyRes([[100, 100, 200, 140]], [0.8])]
            if self.calls == 2:
                # Tile (0,0) finds the same box slightly higher conf + a missed small box at (400, 400)
                return [DummyRes([[102, 101, 202, 141], [400, 400, 480, 430]], [0.9, 0.7])]
            return [DummyRes(np.zeros((0, 4)), [])]

    model = TiledDummyModel()
    boxes = floorplan_tab._predict_boxes(model, img)
    assert model.calls == 6  # 1 full + 2x2 tiles + 1 low-count enhanced fallback pass
    assert len(boxes) == 2   # overlapped box merged, missed small box retained



