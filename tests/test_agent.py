from boxbox.agent import grade_episode

ITEM = {"width": 800, "height": 800, "box": [400, 0, 600, 400]}
VIEWS = [[0, 0, 800, 800], [400, 0, 800, 800]]  # view 1: the right half of the image


def test_answer_tool_in_a_zoomed_view():
    # [0, 0, 500, 500] of view 1 -> x 400..600, y 0..400 px
    view, result = grade_episode(None, '{"view": 1, "bbox_2d": [0, 0, 500, 500]}', None, VIEWS, ITEM)
    assert view == 1
    assert result["iou"] == 1.0


def test_answer_tool_errors():
    assert grade_episode(None, '{"view": 3, "bbox_2d": [0, 0, 500, 500]}', None, VIEWS, ITEM)[1]["failure"] == "invalid_view"
    assert grade_episode(None, '{"view": 0, "bbox": "[0, 0, 5, 5]"}', None, VIEWS, ITEM)[1]["failure"] == "invalid_answer"
    assert grade_episode(None, None, "tool_call_instead_of_answer", VIEWS, ITEM)[1]["failure"] == "tool_call_instead_of_answer"


def test_answer_as_text():
    view, result = grade_episode('[{"bbox_2d": [500, 0, 750, 500], "view": 0}]', None, None, VIEWS, ITEM)
    assert view == 0
    assert result["iou"] == 1.0
