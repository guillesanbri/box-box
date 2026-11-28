from PIL import Image

from boxbox.zoom import VIEW_MAX_SIDE, crop_view, zoom_region

FULL = [0, 0, 800, 800]


def test_zoom_into_full_image():
    region, error = zoom_region([FULL], 0, [0, 0, 500, 250], 800, 800)
    assert error is None
    assert region == [0, 0, 400, 200]


def test_zoom_into_a_zoomed_view():
    # view 1 is the right half of the image; zooming into its left half gives the 2nd quarter
    views = [FULL, [400, 0, 800, 800]]
    region, error = zoom_region(views, 1, [0, 0, 500, 1000], 800, 800)
    assert error is None
    assert region == [400, 0, 600, 800]


def test_zoom_errors():
    assert zoom_region([FULL], 3, [0, 0, 500, 500], 800, 800)[1].startswith("Error: view 3")
    assert zoom_region([FULL], 0, [0, 0, 500], 800, 800)[1].startswith("Error: bbox_2d")
    assert "too small" in zoom_region([FULL], 0, [0, 0, 10, 10], 800, 800)[1]


def test_crop_view_size():
    image = Image.new("RGB", (800, 800))
    view = crop_view(image, [0, 0, 200, 100])
    assert view.size == (VIEW_MAX_SIDE, VIEW_MAX_SIDE // 2)
