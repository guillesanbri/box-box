from boxbox.metrics import IOU_THRESHOLDS, scores


def test_thresholds():
    assert IOU_THRESHOLDS == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def test_acc50_and_macc():
    # no predicted boxes, so the center distance needs no image
    records = [{"iou": iou, "pred_box": None} for iou in (1.0, 0.72, 0.3)]
    s = scores(records)
    assert s["acc50"] == 2 / 3
    # IoU 1.0 passes all 10 thresholds, 0.72 passes 0.50..0.70 (5), 0.3 passes none
    assert abs(s["macc"] - (10 + 5 + 0) / 30) < 1e-9
    assert s["center_dist"] is None
