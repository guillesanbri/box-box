from boxbox.answers import parse_boxes


def test_json_answer():
    text = '```json\n{"bbox_2d": [12, 30.5, 400, 512]}\n```'
    assert parse_boxes(text) == [[12, 30.5, 400, 512]]


def test_several_boxes_in_order():
    assert parse_boxes("[1, 2, 3, 4] and [5,6,7,8]") == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_no_box():
    assert parse_boxes("I cannot find it.") == []
    assert parse_boxes(None) == []


def test_ignores_lists_of_other_lengths():
    assert parse_boxes("[1, 2, 3]") == []
