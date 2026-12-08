import logging
from pathlib import Path

from src.datasets.base_dataset import BaseDataset
from src.datasets.common import Transcription
from src.transforms.common import Transform


class CustomDirDataset(BaseDataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        target_sr: int,
        logger: logging.Logger,
        instance_transforms: dict[str, Transform] | None = None,
    ):
        transcriptions_dir = Path(dataset_dir) / "transcriptions"
        transcriptions = []
        for path in transcriptions_dir.iterdir():
            if not path.is_file() or path.suffix.lower() != ".txt":
                continue
            text = path.read_text(encoding="utf-8-sig").strip()
            transcriptions.append(
                Transcription(id=path.stem, text=text, source_text=text)
            )

        super().__init__(
            transcriptions=transcriptions,
            audio_dir=None,
            target_sr=target_sr,
            logger=logger,
            instance_transforms=instance_transforms,
            save_index=False,
        )
