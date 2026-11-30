from boxbox.answers import grade, parse_boxes, parse_view

ITEM = {"width": 800, "height": 800, "box": [80, 80, 160, 160]}


def test_json_answer():
    text = '```json\n{"bbox_2d": [12, 30.5, 400, 512]}\n```'
    assert parse_boxes(text) == [[12, 30.5, 400, 512]]


def test_several_boxes_in_order():
    assert parse_boxes("[1, 2, 3, 4] and [5,6,7,8]") == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_only_bbox_2d_entries_when_present():
    text = 'The car is at about [495, 458, 562, 560].\n```json\n[{"bbox_2d": [10, 20, 30, 40], "view": 1}]\n```'
    assert parse_boxes(text) == [[10, 20, 30, 40]]
    two = '[{"bbox_2d": [1, 2, 3, 4], "label": "car"}, {"bbox_2d": [5, 6, 7, 8], "label": "van"}]'
    assert parse_boxes(two) == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_no_box():
    assert parse_boxes("I cannot find it.") == []
    assert parse_boxes(None) == []


def test_ignores_lists_of_other_lengths():
    assert parse_boxes("[1, 2, 3]") == []


def test_grade_correct_box():
    # 0..1000 over an 800 px image: [100, 100, 200, 200] -> [80, 80, 160, 160] px
    result = grade('[{"bbox_2d": [100, 100, 200, 200], "label": "x"}]', "stop", ITEM)
    assert result["failure"] is None
    assert result["pred_box"] == [80, 80, 160, 160]
    assert result["iou"] == 1.0


def test_grade_failures():
    assert grade("no idea", "stop", ITEM)["failure"] == "no_box"
    assert grade("[1, 2, 3, 4] [5, 6, 7, 8]", "stop", ITEM)["failure"] == "multiple_boxes"
    assert grade(None, "length", ITEM)["failure"] == "truncated"
    assert grade("[1, 2, 3, 4]", "length", ITEM)["iou"] == 0.0


def test_parse_view():
    assert parse_view('[{"bbox_2d": [1, 2, 3, 4], "view": 2, "label": "x"}]') == 2
    assert parse_view('[{"bbox_2d": [1, 2, 3, 4], "label": "x"}]') == 0


def test_grade_with_region():
    # the model saw only the right half of the image: x in 400..800 px
    result = grade("[0, 0, 1000, 1000]", "stop", ITEM, region=[400, 0, 800, 800])
    assert result["pred_box"] == [400, 0, 800, 800]
