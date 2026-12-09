import json
import logging
import random
from abc import ABC
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.datasets.common import IndexType, SampleType, Transcription
from src.transforms.common import Transform

class BaseDataset(Dataset, ABC):
    supported_audio_extensions = [".wav", ".flac", ".mp3", ".m4a"]

    def __init__(
        self,
        transcriptions: Iterable[Transcription],
        audio_dir: Optional[str | Path],
        target_sr: int,
        logger: logging.Logger,
        size_limit: Optional[int] = None,
        max_audio_length: Optional[int | float] = None,
        shuffle_index: bool = False,
        instance_transforms: Optional[dict[str, Transform]] = None,
        save_index: bool = True,
    ):
        self._has_ground_truth = audio_dir is not None
        self._audio_dir = None if audio_dir is None else Path(audio_dir).resolve()
        self._transcriptions = {
            transcription.id: transcription for transcription in transcriptions
        }

        self._target_sr = target_sr
        self._save_index = save_index

        if not self.has_ground_truth() and save_index:
            raise ValueError("Cannot create index if audio_dir is not given")

        if not save_index:
            self._index_path = None
        else:
            assert self._audio_dir is not None
            transcription_records = [
                (entry_id, transcription.text, transcription.source_text)
                for entry_id, transcription in sorted(self._transcriptions.items())
            ]
            fingerprint = sha256(
                json.dumps(transcription_records, ensure_ascii=True).encode("utf-8")
            ).hexdigest()
            self._index_path = self._audio_dir / f"index-{fingerprint}.json"

        self._logger = logger

        index = self._create_of_load_index()

        if self.has_ground_truth():
            index = self._filter_records_from_dataset(
                index,
                max_audio_length,
            )
    
        index = self._shuffle_and_limit_index(index, size_limit, shuffle_index)
        if not shuffle_index and self.has_ground_truth():
            index = self._sort_index(index)

        self._index: list[dict] = index
        self._instance_transforms = instance_transforms

    def _is_audiofile(self, path: Path) -> bool:
        return path.is_file() and path.suffix.lower() in self.supported_audio_extensions

    def _create_of_load_index(self) -> IndexType:
        if not self._save_index:
            return self._create_index()

        metadata = {
            "version": 1,
            "audio_dir": str(self._audio_dir),
            "target_sr": self._target_sr,
            "has_ground_truth": self.has_ground_truth(),
        }

        assert self._index_path is not None
        if self._index_path.is_file():
            with self._index_path.open(encoding="utf-8") as file:
                cached = json.load(file)
            if cached["metadata"] == metadata:
                index = cached["index"]
                for entry in index:
                    for key in entry:
                        if key.endswith("_path"):
                            entry[key] = Path(entry[key])
                self._validate_index(index)
                self._logger.info("Loaded dataset index from %s", self._index_path)
                return index
            self._logger.info("Index parameters changed; rebuilding %s", self._index_path)

        index = self._create_index()
        serializable = [
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in entry.items()
            }
            for entry in index
        ]
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._audio_dir,
                prefix="index-",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump({"metadata": metadata, "index": serializable}, file, indent=2)
            temporary_path.replace(self._index_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        self._logger.info("Saved dataset index to %s", self._index_path)
        return index

    def _create_index(self) -> IndexType:
        index: IndexType = []

        transcriptions = self._transcriptions
    
        if self.has_ground_truth():
            audio_dir = self._audio_dir

            assert audio_dir is not None
            if not audio_dir.is_dir():
                raise NotADirectoryError(audio_dir)

            audio_paths = {
                audio_path.stem: audio_path
                for audio_path in audio_dir.iterdir()
                if self._is_audiofile(audio_path) and audio_path.stem in transcriptions
            }

            missing_ids = transcriptions.keys() - audio_paths.keys()
            if missing_ids:
                examples = ", ".join(sorted(missing_ids)[:5])
                raise ValueError(f"Missing audio for {len(missing_ids)} IDs: {examples}")

        for entry_id in tqdm(
            sorted(transcriptions),
            desc="Building index",
            unit="Entry",
        ):
            entry = {
                "id": entry_id,
                "text": transcriptions[entry_id].text,
                "source_text": transcriptions[entry_id].source_text,
            }
            if self.has_ground_truth():
                entry["audio_path"] = audio_paths[entry_id]

            index.append(entry)

        self._validate_index(index)
        self._add_lengths_to_index(index, self._target_sr)
        return index

    def _validate_index(
        self,
        index: IndexType,
    ):
        for entry in index:
            essential_fields = [
                "id",
                "text",
                "source_text",
            ]
            if self.has_ground_truth():
                essential_fields.append("audio_path")

            for essential_field in essential_fields:
                if essential_field not in entry:
                    raise ValueError(
                        f"'{essential_field}' must be in each dataset item"
                    )

    def _add_lengths_to_index(
        self,
        index: IndexType,
        target_sr: int,
    ) -> None:
        if not self.has_ground_truth():
            return
    
        for entry in tqdm(index, desc="Reading audio metadata", unit="record"):
            self._validate_audio(entry["audio_path"])
            info = self._get_audio_info(entry["audio_path"])

            entry_frames = info.frames
            entry_samplerate = info.samplerate
            if entry_samplerate != target_sr:
                raise ValueError(
                    f"Target samplerate is {target_sr} but item has {entry_samplerate}"
                )

            entry["audio_frames"] = entry_frames
            entry["audio_len"] = entry_frames / target_sr

    def has_ground_truth(self) -> bool:
        return self._has_ground_truth

    def __len__(self):
        return len(self._index)

    def __getitem__(self, ind: int):
        data_dict = self._index[ind]
        entry = {}
    
        has_spectrogram: bool = (
            self._instance_transforms is not None
            and "get_spectrogram" in self._instance_transforms
        )

        entry["sample_rate"] = self._target_sr
        entry["id"] = data_dict["id"]
        entry["text"] = data_dict["text"]
        entry = self._preprocess_data(entry, "text")
        entry["source_text"] = data_dict["source_text"]

        if self.has_ground_truth():
            entry["audio_original"] = self._load_audio(data_dict["audio_path"])
            entry["audio"] = entry["audio_original"].detach().clone()
            entry = self._preprocess_data(entry, "audio")

            if has_spectrogram:
                entry["audio_spectrogram"] = self._get_spectrogram(entry["audio"]).squeeze(0)
                sample = self._preprocess_data(entry, "audio_spectrogram")

        return entry

    def _load_audio(
        self,
        path: Path | str,
    ) -> torch.Tensor:
        samples, sr = sf.read(path, dtype="float32", always_2d=True)
        audio_tensor = torch.from_numpy(samples.T)
        audio_tensor = audio_tensor[0:1, :]
        target_sr = self._target_sr
        if sr != target_sr:
            audio_tensor = torchaudio.functional.resample(audio_tensor, sr, target_sr)
        return audio_tensor

    def _get_spectrogram(
        self,
        audio: torch.Tensor,
    ):
        assert self._instance_transforms is not None
        return self._instance_transforms["get_spectrogram"](audio)

    def _preprocess_data(
        self, entry: SampleType, allowed_to_preprocess: str | Iterable[str]
    ):
        if isinstance(allowed_to_preprocess, str):
            allowed_to_preprocess = (allowed_to_preprocess,)

        if self._instance_transforms is not None:
            for transform_name in self._instance_transforms.keys():
                if transform_name == "get_spectrogram":
                    continue
                if transform_name not in allowed_to_preprocess:
                    continue

                entry[transform_name] = self._instance_transforms[transform_name](
                    entry[transform_name]
                )
        return entry

    def _filter_records_from_dataset(
        self,
        index: IndexType,
        max_audio_length: Optional[int | float],
    ) -> list:
        initial_size = len(index)
        if not initial_size:
            return index
        if max_audio_length is not None:
            exceeds_audio_length = (
                np.array([el["audio_len"] for el in index]) >= max_audio_length
            )
            _total = exceeds_audio_length.sum()
            self._logger.info(
                f"{_total} ({_total / initial_size: .1%}) records are longer then "
                f"{max_audio_length} seconds. Excluding them."
            )
        else:
            exceeds_audio_length = False

        if max_audio_length is not None and exceeds_audio_length.any():
            _total = exceeds_audio_length.sum()
            index = [
                el for el, exclude in zip(index, exceeds_audio_length) if not exclude
            ]
            self._logger.info(
                f"Filtered {_total} ({_total / initial_size: .1%}) records from dataset"
            )

        return index

    def _validate_audio(
        self,
        audio_path: Path | str,
    ):
        audio_path = Path(audio_path)
        if not self._is_audiofile(audio_path):
            raise ValueError(f"audio path {audio_path} is incorrect")

    @staticmethod
    def _get_audio_info(
        audio_path: Path | str,
    ):
        info = sf.info(str(audio_path))
        return info

    @staticmethod
    def _sort_index(index: IndexType):
        return sorted(index, key=lambda x: x["audio_len"])

    @staticmethod
    def _shuffle_and_limit_index(
        index: IndexType, size_limit: Optional[int], shuffle_index: bool
    ):
        if shuffle_index:
            random.seed(42)
            random.shuffle(index)

        if size_limit is not None:
            index = index[:size_limit]
        return index
