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
