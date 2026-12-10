import logging
from pathlib import Path

from src.datasets.base_dataset import BaseDataset
from src.datasets.common import Transcription
from src.transforms.common import Transform


class PromptDataset(BaseDataset):
    def __init__(
        self,
        text: str,
        sample_rate: int,
    ):
        self.text = text
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return 1

    def __getitem__(self, ind: int):
        if ind not in [0, -1]:
            raise ValueError(f"Prompt dataset has only one entry, but got ind = {ind}")

        return {
            "id": "prompt",
            "text": self.text,
            "sample_rate": self.sample_rate,
        }

    def has_ground_truth(self) -> bool:
        return False
