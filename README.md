# box-box

# TL;DR

This project distills the referring expression comprehension (REC, a visual grounding task: find the object a text describes) and detection abilities of a larger VLM into a smaller one by fine-tuning it on teacher thinking traces (SFT), and then training further with RLVR in a multi-turn agentic environment with tools (the model thinks -> zooms into regions of the image -> looks at the result -> thinks again -> answers with boxes).

![The final model answering a test question: it finds the white bus in the full image, zooms in, and answers with a box around the black sedan to its lower right](report/figures/test_right_flow_white_bus.png)

# Goal

The goal is to explore a full post-training pipeline at small scale:

- Distillation from a stronger teacher (rejection-sampled SFT on thinking traces).
- RLVR with a programmatic verifier (IoU-based reward), including reward design and spotting reward hacking.
- Multi-turn tool use: an agentic loop where the model decides when and where to zoom.

# Overview

- **Task:** one image and one sentence in, one box out.
- **Student:** Qwen3.5-0.8B.
- **Stages:** single-turn SFT -> SFT on multi-turn zoom episodes -> RLVR on the same zoom episodes.
- **Stack:** plain PyTorch training loops, Hugging Face models and vLLM for sampling. No RL framework.

# Data

[AerialVG](https://huggingface.co/datasets/IPEC-COMMUNITY/AerialVG): sentences that describe objects in VisDrone drone images. The targets are small, and the viewpoint is slightly out of distribution for most VLMs.

Each sentence has exactly one target, described by its relation to other objects (~20 words): *"A white sedan is driving on the road, with a black sedan at the bottom left."*

| Set | Items | Used for |
|---|---|---|
| `train_3k` | 3,000 | teacher traces for SFT, prompts for RL |
| `val_300` | 300 | comparing runs and choosing checkpoints |
| `test_1k` | 1,000 | final numbers |

- Each set is balanced by target size: 1/3 small, 1/3 medium, 1/3 large.
- The official splits share images between train, val and test, so we split again by place: all the images of one VisDrone group go to the same split.

# Single-turn SFT

The model sees the image once and answers directly. Two versions, to see what the reasoning adds:

| | Labels only | Reasoning |
|---|---|---|
| The model learns to write | the box | the thinking, then the box |
| Source | dataset labels | Qwen4-35B-A3B, with thinking on |
| Examples | 3,000, one per item | 2,616 traces of 2,186 items |

The traces are rejection-sampled: we keep the ones with IoU >= 0.5 and sample the failed items again, up to 12 tries.

Boxes are always `[x1, y1, x2, y2]` in 0-1000 coordinates, the format Qwen3.5 already uses.

# Zoom harness

An episode has up to 3 assistant turns. On each one the model thinks and calls a tool:

- `zoom(view, bbox_2d)` returns a crop of the original image as a new view. View 0 is the full image.
- `answer(view, bbox_2d)` gives the final box and ends the episode.

How it works:

- **Coordinates:** the model uses the coordinates of the view it is looking at, and the harness maps them back to the full image.
- **Crops:** at least 128 px per side (smaller regions are grown around their center), resized to 800 px on the longer side.
- **Zoom as focus:** the model already sees the full image at its original resolution, so a zoom adds no new pixels. It helps the model focus.
- **Errors:** a wrong call gets a message that says what was wrong, and uses up the turn.
- **Context:** the whole conversation is kept, including the thinking. The exception is the third turn, where the chat template drops the thinking of the first two.
- **Last turn:** a user message asks for the final answer. Both tools stay available, so each prompt starts with the previous one and vLLM can reuse its cache. Zooming again counts as a failure.

The same harness is used for the teacher's traces, RL and evaluation.

# Zoom SFT

- **Teacher:** Qwen3.8-27B in the zoom harness, 4 episodes per item. We keep one right episode per item: 1,962 in total.
- **Repaired episodes:** many start with a failed call, because the teacher uses a wrong argument name. We remove the failed turn when the next one repeats the same zoom correctly.
- **Loss:** only on the assistant turns, each one in the context it was generated in.

# RLVR

A GRPO-style loop, fully on-policy. It starts from the zoom SFT model and trains a new LoRA. Each step:

1. **Sample:** vLLM runs 8 episodes for each of 16 items with the current model.
2. **Reward:** IoU of the final box - 0.01 per zoom. An episode without a valid answer gets an IoU of 0.
3. **Advantage:** reward - mean reward of the item's 8 episodes. Items where all 8 get the same reward are skipped.
4. **Update:** one gradient step on the sampled tokens, weighted by the advantage.
5. **Sync:** the LoRA is merged into the weights, and vLLM reloads them and clears its caches.

Design choices:

- **Sampling at temperature 1, without top-k or top-p.** The policy that samples is then exactly the one being trained.
- **No clipping and no KL term.** Each batch is used for a single step, so there is no old policy to stay close to.
- **No division by the standard deviation and no normalization per answer length**, as in Dr. GRPO.
- **LoRA:** rank 16 on the language model (the vision encoder is frozen), learning rate 2e-5, 300 steps.

Besides reward and accuracy, we track entropy, response length, zooms per episode and the gap between the log-probabilities of vLLM and the trainer.

# Evaluation

- **Acc@0.5:** share of items where the box has IoU >= 0.5 with the label. Also reported by target size.
- **mAcc:** accuracy averaged over the IoU thresholds from 0.50 to 0.95, to see how tight the boxes are.
- **Uncertainty:** 95% bootstrap intervals over the items. Two models are compared on the same items, with a paired bootstrap and McNemar's test.
- **Forgetting:** MMStar, OCRBench, POPE and GSM8K, to check that the model keeps its general abilities.
