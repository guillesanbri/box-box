from PIL import Image

from boxbox import zoom
from boxbox.zoom import VIEW_MAX_SIDE, check_argument_names, crop_view, zoom_region

FULL = [0, 0, 800, 800]


def test_zoom_into_full_image():
    region, error, expanded = zoom_region([FULL], 0, [0, 0, 500, 250], 800, 800)
    assert error is None and not expanded
    assert region == [0, 0, 400, 200]


def test_zoom_into_a_zoomed_view():
    # view 1 is the right half of the image; zooming into its left half gives the 2nd quarter
    views = [FULL, [400, 0, 800, 800]]
    region, error, expanded = zoom_region(views, 1, [0, 0, 500, 1000], 800, 800)
    assert error is None and not expanded
    assert region == [400, 0, 600, 800]


def test_small_region_is_expanded_around_its_center():
    # 40x40 px around (400, 400) -> 128x128 px around the same center
    region, error, expanded = zoom_region([FULL], 0, [475, 475, 525, 525], 800, 800)
    assert error is None and expanded
    assert region == [336, 336, 464, 464]


def test_small_region_at_the_border_is_shifted_inside():
    region, _, expanded = zoom_region([FULL], 0, [0, 0, 10, 10], 800, 800)
    assert expanded
    assert region == [0, 0, 128, 128]


def test_small_region_is_rejected_when_expansion_is_off(monkeypatch):
    monkeypatch.setattr(zoom, "EXPAND_SMALL_REGIONS", False)
    assert "too small" in zoom_region([FULL], 0, [0, 0, 10, 10], 800, 800)[1]


def test_zoom_errors():
    assert zoom_region([FULL], 3, [0, 0, 500, 500], 800, 800)[1].startswith("Error: view 3")
    assert zoom_region([FULL], 0, [0, 0, 500], 800, 800)[1].startswith("Error: bbox_2d")


def test_check_argument_names():
    assert check_argument_names({"view": 0, "bbox_2d": [0, 0, 500, 500]}) is None
    assert check_argument_names({"view": 0, "bbox": "[0, 0, 500, 500]"}).startswith("Error: unknown argument 'bbox'.")


def test_crop_view_size():
    image = Image.new("RGB", (800, 800))
    view = crop_view(image, [0, 0, 200, 100])
    assert view.size == (VIEW_MAX_SIDE, VIEW_MAX_SIDE // 2)
