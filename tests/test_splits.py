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


def values_in(path, key):
    return {json.loads(line)[key] for line in open(path)}


def test_aerialvg_no_image_or_group_shared_between_splits():
    for key in ("image", "group"):
        values = {s: values_in(SPLITS / "aerialvg" / f"{s}_all.jsonl", key) for s in ("train", "val", "test")}
        assert not values["train"] & values["val"]
        assert not values["train"] & values["test"]
        assert not values["val"] & values["test"]


def test_aerialvg_subsets_come_from_their_split():
    for subset, split in [("train_3k", "train"), ("val_300", "val"), ("test_1k", "test")]:
        assert (values_in(SPLITS / "aerialvg" / f"{subset}.jsonl", "id")
                <= values_in(SPLITS / "aerialvg" / f"{split}_all.jsonl", "id"))


def test_subsets_have_one_item_per_image():
    for subset in ("train_3k", "val_300", "test_1k"):
        lines = open(SPLITS / f"{subset}.jsonl").read().splitlines()
        assert len(lines) == len(images_in(SPLITS / f"{subset}.jsonl"))
