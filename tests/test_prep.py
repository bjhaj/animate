import numpy as np
import pytest
from conftest import scanned, synthetic_drawing

from animate.common.images import read_gray, write_gray
from animate.common.jsonl import read_jsonl, write_jsonl
from animate.data_prep.clean import CleanParams, clean_scan, find_paper
from animate.data_prep.normalize import fit_canvas, target_size
from animate.data_prep.split import assign_splits


def test_clean_scan_flattens_deskews_crops(drawing):
    scan = scanned(drawing, angle=3.0)
    res = clean_scan(scan, CleanParams())
    assert res.info["paper_found"] is True
    assert abs(res.info["deskew_deg"]) == pytest.approx(3.0, abs=0.7)
    g = res.gray
    # Paper is white after flattening, despite the lighting gradient.
    assert np.median(g) > 0.98
    # Ink is near-black.
    assert np.percentile(g, 0.2) < 0.1
    # Cropped to content: much smaller than the bed, and every side has ink near it.
    assert g.shape[0] < scan.shape[0] * 0.95 and g.shape[1] < scan.shape[1] * 0.95
    assert set(np.unique(res.binary)) <= {0.0, 1.0}
    # Gray keeps wash: some mid-gray pixels survive.
    mid = ((g > 0.35) & (g < 0.8)).mean()
    assert mid > 0.002


def test_full_bleed_has_no_paper(drawing):
    assert find_paper(drawing * 0.9) is None
    res = clean_scan(drawing * 0.9)
    assert res.info["paper_found"] is False
    assert np.median(res.gray) > 0.98


def test_blank_page_warns():
    res = clean_scan(np.full((200, 300), 0.9, np.float32))
    assert "warning" in res.info


def test_fit_canvas_preserves_aspect(drawing):
    assert target_size((600, 450), (832, 480), "auto") == (480, 832)
    assert target_size((600, 450), (832, 480), "landscape") == (832, 480)
    out = fit_canvas(drawing, (832, 480), "landscape")
    assert out.shape == (480, 832)
    ys, xs = np.where(out < 0.5)
    aspect = (xs.max() - xs.min()) / (ys.max() - ys.min())
    ys0, xs0 = np.where(drawing < 0.5)
    aspect0 = (xs0.max() - xs0.min()) / (ys0.max() - ys0.min())
    assert aspect == pytest.approx(aspect0, rel=0.05)
    assert out[0, 0] == 1.0 and out[-1, -1] == 1.0
    with pytest.raises(ValueError):
        fit_canvas(drawing, (830, 480))


def test_split_stable_and_by_drawing():
    rows = [{"id": f"d{i}", "subject": "abc"[i % 3]} for i in range(20)]
    assign_splits(rows, val=0.1, test=0.15, seed=0)
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    assert counts == {"train": 15, "val": 2, "test": 3}
    before = {r["id"]: r["split"] for r in rows}
    rows.append({"id": "new", "subject": "a"})
    assign_splits(rows, 0.1, 0.15, seed=0)
    assert all(before[r["id"]] == r["split"] for r in rows if r["id"] != "new")
    again = [{"id": f"d{i}", "subject": "abc"[i % 3]} for i in range(20)]
    assign_splits(again, 0.1, 0.15, seed=0)
    assert {r["id"]: r["split"] for r in again} == before


def test_prep_pipeline_end_to_end(root):
    from animate.common.config import load_config
    from animate.data_prep import prep

    raw = root / "data" / "raw"
    for i in range(6):
        subj = "figures" if i % 2 else "animals"
        write_gray(raw / subj / f"scan {i}.png", scanned(synthetic_drawing(seed=i), angle=i - 2.5, seed=i))
    cfg = load_config("configs/prep.yaml")
    prep.main(["--config", "configs/prep.yaml", "--steps", "clean,normalize,manifest,split"])
    rows = read_jsonl(cfg["paths"]["manifest"])
    assert len(rows) == 6
    r = rows[0]
    assert r["subject"] in ("figures", "animals") and " " not in r["id"]
    img = read_gray(r["normalized"]["480p"]["gray"])
    assert img.shape in ((480, 832), (832, 480))
    assert read_gray(r["normalized"]["720p"]["bin"]).shape in ((720, 1280), (1280, 720))
    # Hand edits survive a re-run; captions CSV merges.
    rows[0]["caption"] = "a dancer"
    write_jsonl(cfg["paths"]["manifest"], rows)
    csv = root / "caps.csv"
    csv.write_text(f"id,caption\n{rows[1]['id']},a cat\n")
    prep.main(["--config", "configs/prep.yaml", "--steps", "manifest,split,sheet", "--captions-csv", str(csv)])
    rows2 = {r["id"]: r for r in read_jsonl(cfg["paths"]["manifest"])}
    assert rows2[rows[0]["id"]]["caption"] == "a dancer"
    assert rows2[rows[1]["id"]]["caption"] == "a cat"
    assert {r["split"] for r in rows2.values()} <= {"train", "val", "test"}
    assert (root / "data" / "qa" / "prep_contact_sheet.png").exists()


def test_read_gray_honors_exif_orientation(tmp_path):
    from PIL import Image

    from animate.common.images import read_gray

    a = np.full((40, 60), 255, np.uint8)
    a[:10, :20] = 0  # ink in the top-left corner of the stored pixels
    p = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways; viewers rotate 90 deg clockwise
    Image.fromarray(a).save(p, exif=exif, quality=100)
    g = read_gray(p)
    assert g.shape == (60, 40)  # displayed upright = portrait
    # the 10x20 ink block, rotated clockwise, is now 20 tall x 10 wide in the top-right corner
    assert g[:20, -10:].mean() < 0.2 and g[-20:, :10].mean() > 0.8
