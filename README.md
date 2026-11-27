# box-box

# TL;DR

This project distills the visual grounding / detection abilities of a larger VLM into a smaller one by fine-tuning it on teacher thinking traces (SFT), and then training further with RLVR in a multi-turn agentic environment with tools (the model thinks -> zooms into regions of the image -> looks at the result -> thinks again -> answers with boxes).

# Goal

The goal is to explore a full post-training pipeline at small scale:

- Distillation from a stronger teacher (rejection-sampled SFT on thinking traces).
- RLVR with a programmatic verifier (IoU-based reward), including reward design and spotting reward hacking.
- Multi-turn tool use: an agentic loop where the model decides when and where to zoom.

# Task

## v0: single-target grounding

Image + text input -> exactly one box.

- Data: DIOR-RSVG (see [Data](#Data)).
- Output: one box.
- Metrics: Acc@0.5 (share of answers with IoU >= 0.5), mean IoU, both overall and per target size (small / medium / large, see [Data](#Data)).

# Data

Aerial grounding -> Small objects seen from an unusual viewpoint, so the task is slightly off the distribution VLMs usually see + real value in zooming. Grounded queries refer to specific objects ("the vehicle next to the roundabout"), training a traditional object detector or an open vocab one wouldn't solve the problem.

## v0: DIOR-RSVG
 
- 38,320 image-expression pairs over 17,402 images (800x800), 20 categories, built on DIOR. Expressions are template-generated (~7.5 words on average). One box per expression.
- Source: HF dataset `LittleCollections/DIOR-RSVG` (original release: VOC-style XML per image, JPEGs, official `train/val/test.txt` index files).
- Item = one `<object>` of an annotation file: image, expression, category, box in pixels `[x1, y1, x2, y2]`. Item id = `<image stem>_<object index>`.
- Size buckets, from the box area in pixels (COCO thresholds): small < 32², medium < 96², large otherwise. Over all items: small 17%, medium 29%, large 54%.
- Splits (`splits/`, built by `scripts/prepare_data.py`, seed 0): our own split **by image**, not the official one (the official split shares images between train and test, see the first check below).

| Split | Images | All items (`*_all.jsonl`) | Working subset |
|---|---|---|---|
| Train | 12,181 (70%) | 26,830 | `train_3k.jsonl` |
| Val | 1,740 (10%) | 3,788 | `val_300.jsonl` |
| Test | 3,481 (20%) | 7,700 | `test_1k.jsonl` |

Working subsets: one item per image, balanced by size (1/3 small, 1/3 medium, 1/3 large). "Overall" metrics on them are therefore over a size-balanced set, not the natural distribution.

### Checks on download

- [x] Split leakage by image: The official split shares 2,449 images between train and val, 4,206 between train and test and 1,115 between val and test, so we re-split by image. `tests/test_splits.py` checks there is no overlap.
- [x] Target size distribution: Plenty of small targets overall, but picking one item per image gives only ~10% small, hence the size-balanced subsets.
- [x] Box format: Qwen3.5 answers `[x1, y1, x2, y2]` in **0-1000 relative coordinates** of the image it is shown (whatever its pixel size). We use this format everywhere the model reads or writes boxes; labels stay in pixels and are converted with `boxbox/boxes.py`. Checked with `scripts/check_box_format.py`: the same image sent at 800 px and 480 px gives the same coordinates (median ratio 1.00; pixels would give 0.60), and answers go above 800. On 30 val items, Qwen3.5-2B scores mean IoU 0.54 when read as 0-1000 and 0.09 when read as pixels. With a neutral prompt (`--prompt neutral`: "give its bounding box", no format, key or scale), 59/60 answers come unprompted as ```` ```json [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}] ``` ````, 0-1000, corners (`xyxy` mean IoU 0.57 vs 0.11 for `[x, y, w, h]`). So this list-of-objects JSON is the model's native format, asking for it does not bias the model.
- [x] Duplicates: 1 repeated (image, expression) pair; both are removed.

### Reproducing

```bash
uv sync
uv run hf download LittleCollections/DIOR-RSVG --repo-type dataset --local-dir data/raw/dior_rsvg
(cd data/raw/dior_rsvg && unzip -q Annotations.zip && unzip -q JPEGImages.zip)
uv run scripts/prepare_data.py   # writes splits/
uv run pytest
```
