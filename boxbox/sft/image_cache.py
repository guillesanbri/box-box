"""Disk cache of the frozen ViT's output (the image embeddings) for SFT.

While the ViT is frozen, its output for an image never changes, so it is
computed once per image and saved, instead of once per image per epoch (and
per validation). The cache is only valid for the student model it was built
with (its ViT and its processor's image resizing).

An image is a trace's full image (region None) or a zoomed view of it: the
region of the original image, cropped and resized as the zoom tool does.
"""

from pathlib import Path

import torch

from boxbox.data import load_image
from boxbox.zoom import crop_view


def image_cache_path(cache_dir: Path, trace, region=None) -> Path:
    """Cache file of a trace's image: <cache_dir>/<dataset>/<image path>.pt, or for a
    zoomed view <image path>.crop-<x1>-<y1>-<x2>-<y2>.pt (the region as crop_view rounds it)."""
    name = trace["image"]
    if region is not None:
        name += ".crop-" + "-".join(str(round(v)) for v in region)
    return cache_dir / trace["dataset"] / f"{name}.pt"


def view_image(trace, region=None):
    """The full image (region None) or the zoomed view of a region, as the model saw it."""
    image = load_image(trace)
    return image if region is None else crop_view(image, region)


@torch.inference_mode()
def build_image_cache(model, processor, images, cache_dir: Path):
    """Run the ViT on every image that isn't cached yet and save
    {"image_embeds", "image_grid_thw"} per image. `images` is a list of
    (trace, region) pairs (region None for the full image).

    The ViT runs as in training (bf16 autocast, one image per call), so the
    cached embeddings are the ones training would compute.
    """
    to_build = {}  # cache path -> (trace, region)
    for trace, region in images:
        path = image_cache_path(cache_dir, trace, region)
        if not path.exists():
            to_build[path] = (trace, region)
    print(f"Image cache {cache_dir}: {len(to_build)} images to build")

    device = model.device
    for i, (path, (trace, region)) in enumerate(to_build.items()):
        image_inputs = processor.image_processor(
            images=[view_image(trace, region)], return_tensors="pt"
        )
        grid_thw = image_inputs["image_grid_thw"]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            vision_outputs = model.model.get_image_features(
                image_inputs["pixel_values"].to(device),
                grid_thw.to(device),
                return_dict=True,
            )
        image_embeds = vision_outputs.pooler_output[0].cpu()  # N image tokens, H

        # write to a temporary file first, so an interrupted run leaves no
        # half-written file behind
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        torch.save({"image_embeds": image_embeds, "image_grid_thw": grid_thw}, tmp_path)
        tmp_path.rename(path)

        if (i + 1) % 200 == 0:
            print(f"  {i + 1} / {len(to_build)}", flush=True)
