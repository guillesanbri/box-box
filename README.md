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
- Metrics: Acc@0.5 (share of answers with IoU >= 0.5), mean IoU, both overall and per target size (small / medium / large relative to the image).
