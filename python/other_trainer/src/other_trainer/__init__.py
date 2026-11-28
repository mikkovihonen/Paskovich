"""Clean-room Apple Silicon MPS trainer for `OtherRoformer5` (`CC-BY 4.0` corpora)."""

from __future__ import annotations

from other_trainer.dataset import (
    CCBYOtherDataset,
    OtherTrackGroup,
    assert_cc_by_compliant_root,
    midi_program_to_other_stem5,
)
from other_trainer.train import train_model

__all__ = [
    "CCBYOtherDataset",
    "OtherTrackGroup",
    "assert_cc_by_compliant_root",
    "midi_program_to_other_stem5",
    "train_model",
]
