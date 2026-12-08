import logging
import random
from pathlib import Path
from typing import Literal, Optional

from src.datasets.base_dataset import BaseDataset
from src.datasets.common import Transcription
from src.transforms.common import Transform


class LJSpeech(BaseDataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        target_sr: int,
        logger: logging.Logger,
        shuffle_index: bool = False,
        instance_transforms: Optional[dict[str, Transform]] = None,
        max_audio_length: Optional[int | float] = None,
        size_limit: Optional[int] = None,
        use_index: bool = True,
        data_split: Literal["all", "train", "val"] = "all",
        val_size: int | float = 0.01,
        seed: int = 777,
    ):
        if data_split not in ("all", "train", "val"):
            raise ValueError(f"Unknown LJSpeech split: {data_split!r}")

        dataset_dir = Path(dataset_dir)
        metadata_path = dataset_dir / "metadata.csv"
        transcriptions = []
        with metadata_path.open(encoding="utf-8") as metadata:
            for line_number, line in enumerate(metadata, start=1):
                fields = line.rstrip("\r\n").split("|")
                if len(fields) != 3:
                    raise ValueError(f"{metadata_path}:{line_number}: expected three fields")
                entry_id, source_text, text = fields
                transcriptions.append(
                    Transcription(id=entry_id, text=text, source_text=source_text)
                )

        if data_split != "all":
            if isinstance(val_size, float):
                if not 0 < val_size < 1:
                    raise ValueError("A fractional val_size must be between 0 and 1")
                val_count = int(len(transcriptions) * val_size)
            else:
                val_count = val_size

            if not 0 < val_count < len(transcriptions):
                raise ValueError("val_size must leave at least one item in each split")

            transcriptions.sort(key=lambda transcription: transcription.id)
            random.Random(seed).shuffle(transcriptions)
            if data_split == "val":
                transcriptions = transcriptions[:val_count]
            else:
                transcriptions = transcriptions[val_count:]

        super().__init__(
            transcriptions=transcriptions,
            audio_dir=dataset_dir / "wavs",
            target_sr=target_sr,
            logger=logger,
            shuffle_index=shuffle_index,
            instance_transforms=instance_transforms,
            max_audio_length=max_audio_length,
            size_limit=size_limit,
            save_index=use_index,
        )
