from boxbox.boxes import center_distance, clip_and_order, iou, model_to_pixels, recall, size_bucket


def test_iou_identical():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0


def test_iou_disjoint():
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_iou_half_overlap():
    # intersection 50, union 150
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 50 / 150) < 1e-9


def test_recall():
    label = [10, 10, 20, 20]
    assert recall([0, 0, 100, 100], label) == 1.0  # contains the label, however big
    assert recall([10, 10, 15, 20], label) == 0.5
    assert recall([30, 30, 40, 40], label) == 0.0


def test_size_bucket():
    assert size_bucket([0, 0, 31, 31]) == "small"
    assert size_bucket([0, 0, 32, 32]) == "medium"
    assert size_bucket([0, 0, 96, 96]) == "large"


def test_model_to_pixels_full_image():
    assert model_to_pixels([0, 0, 1000, 500], [0, 0, 800, 800]) == [0, 0, 800, 400]


def test_model_to_pixels_crop():
    # region is the right half of an 800x800 image
    assert model_to_pixels([0, 0, 500, 1000], [400, 0, 800, 800]) == [400, 0, 600, 800]


def test_clip_and_order():
    assert clip_and_order([900, -5, 100, 50], 800, 800) == [100, 0, 800, 50]


def test_center_distance():
    # centers (5, 5) and (8, 9): a 3-4-5 triangle
    assert center_distance([0, 0, 10, 10], [6, 6, 10, 12]) == 5.0
