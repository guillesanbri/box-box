import json
from pathlib import Path

SPLITS = Path(__file__).resolve().parent.parent / "splits"


def images_in(path):
    return {json.loads(line)["image"] for line in open(path)}


def test_no_image_shared_between_splits():
    images = {name: images_in(SPLITS / f"{name}_all.jsonl") for name in ("train", "val", "test")}
    assert not images["train"] & images["val"]
    assert not images["train"] & images["test"]
    assert not images["val"] & images["test"]


def test_subsets_come_from_their_split():
    for subset, split in [("train_3k", "train"), ("val_300", "val"), ("test_1k", "test")]:
        assert images_in(SPLITS / f"{subset}.jsonl") <= images_in(SPLITS / f"{split}_all.jsonl")


def test_subsets_have_one_item_per_image():
    for subset in ("train_3k", "val_300", "test_1k"):
        lines = open(SPLITS / f"{subset}.jsonl").read().splitlines()
        assert len(lines) == len(images_in(SPLITS / f"{subset}.jsonl"))
