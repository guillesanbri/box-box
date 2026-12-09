"""Helpers to measure the training speed (scripts/sft_single_turn.py --profile)."""

import subprocess
from pathlib import Path

import torch

# The code whose speed we measure: a change here makes the commit "-dirty".
SFT_CODE = ["boxbox/sft", "scripts/sft_single_turn.py", "configs"]


def git_commit(project_dir: Path):
    """Short hash of HEAD, plus "-dirty" if the SFT code has uncommitted changes."""
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=project_dir, capture_output=True, text=True, check=True,
    ).stdout.strip()
    # git diff --quiet exits with 1 when there are differences
    dirty = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *SFT_CODE], cwd=project_dir
    ).returncode != 0
    return commit + ("-dirty" if dirty else "")


def gpu_busy_seconds(prof):
    """Seconds in which the GPU was running at least one kernel, copy or memset.

    The union of the intervals of all the GPU events, so kernels that overlap
    (on different streams) count once.
    """
    intervals = sorted(
        (e.time_range.start, e.time_range.end)  # microseconds
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    )
    busy = 0.0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start > current_end:  # a gap: the GPU was idle
            busy += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    busy += current_end - current_start
    return busy / 1e6
