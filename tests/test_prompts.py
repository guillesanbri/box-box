from boxbox import agent
from boxbox.single_turn import prompt_for


def test_dior_prompt_unchanged():
    # the DIOR baselines were run with exactly this prompt
    assert prompt_for({"dataset": "dior_rsvg", "expression": "The ship in the middle"}) == (
        'Locate "The ship in the middle" in the image. '
        'Output its bounding box in JSON format: [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]'
    )


def test_aerialvg_prompt_names_the_main_object():
    prompt = prompt_for({"dataset": "aerialvg", "expression": "A red car, a bus on the left."})
    assert prompt.startswith('Locate the main object described in "A red car, a bus on the left."')
    assert prompt.endswith('[{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]')


def test_dior_agent_prompt_unchanged():
    # the DIOR zoom baselines were run with exactly this prompt
    assert agent.prompt_for({"dataset": "dior_rsvg", "expression": "The ship in the middle"}) == (
        'Locate "The ship in the middle" in the image. '
        "Before answering, you can use the zoom tool to look at a region in more detail. "
        "Every image you see is a view: view 0 is the full image, and each zoom returns a new view. "
        "You can zoom at most 2 times. "
        'Output the final bounding box in JSON format: [{"bbox_2d": [x1, y1, x2, y2], "view": <view number>, "label": "..."}], '
        "with the coordinates relative to that view."
    )


def test_agent_and_single_turn_share_the_task_sentence():
    item = {"dataset": "aerialvg", "expression": "A red car, a bus on the left."}
    task = 'Locate the main object described in "A red car, a bus on the left."'
    assert prompt_for(item).startswith(task)
    assert agent.prompt_for(item).startswith(task)
