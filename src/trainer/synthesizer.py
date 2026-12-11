import logging
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch
import torch.nn as nn
from omegaconf.dictconfig import DictConfig
from tqdm.auto import tqdm

from src.logger import CometMLWriter, WandBWriter
from src.metrics.base_metric import BaseMetric
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer
from src.model.base_model import BaseModel
from src.model.base_acoustic_model import BaseAcousticModel


class Synthesizer(BaseTrainer):
    def __init__(
        self,
        model: BaseModel,
        acoustic_model: BaseAcousticModel,
        config: DictConfig,
        device: torch.device | str,
        dataloaders: dict[str, torch.utils.data.DataLoader],
        save_path: Optional[Path],
        logger: logging.Logger,
        metrics: dict[str, Iterable[BaseMetric]],
        batch_transforms: dict[str, Callable],
        spectrogram_functor: nn.Module,
        skip_model_load: bool = False,
        *,
        writer: CometMLWriter | WandBWriter | None = None,
    ):
        if not skip_model_load and config.trainer.get("from_pretrained") is None:
            raise ValueError("Provide checkpoint or set skip_model_load=True")

        self.config = config
        self.cfg_trainer = self.config.trainer

        self.device = device
        self.logger = logger
        self.writer = writer

        self.model = model
        self.acoustic_model = acoustic_model
        self.batch_transforms = batch_transforms
        self.spectrogram_functor = spectrogram_functor

        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        self.save_path = save_path

        self.metrics = metrics
        self.evaluation_metrics = MetricTracker(
            [m.name for m in self.metrics["inference"] if m.avg_type() == "mean"],
            sum_keys=[
                m.name for m in self.metrics["inference"] if m.avg_type() == "sum"
            ],
        )

        if not skip_model_load:
            self._from_pretrained(config.trainer.get("from_pretrained"))

    def run_inference(self):
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs

            for key, value in logs.items():
                self.logger.info("%s/%s: %.6f", part, key, value)
                if self.writer is not None:
                    self.writer.add_scalar(key, value)

        return part_logs

    def process_batch(
        self,
        batch: dict,
        metrics: MetricTracker,
        part: str,
    ):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        batch.update(self.acoustic_model(**batch))
        batch["synth_audio_spectrogram"] = batch["synth_audio_spectrogram"].to(self.device)
        batch.update(self.model.generate(
            audio_spectrogram=batch["synth_audio_spectrogram"]
        ))
        audio_generated = batch["audio_generated"]
        batch["audio_generated_spectrogram"] = self.spectrogram_functor(
            audio_generated
        ).squeeze(1)
        hop_length = self.spectrogram_functor.transform.hop_length
        batch["audio_generated_length"] = (
            batch["synth_audio_spectrogram_length"] * hop_length
        ).clamp(max=audio_generated.shape[-1])
        batch["audio_generated_spectrogram_length"] = (
            batch["audio_generated_length"] // hop_length
        ).clamp(max=batch["audio_generated_spectrogram"].shape[-1])

        for met in self.metrics["inference"]:
            if met.needs_ground_true() and not self.evaluation_dataloaders[part].dataset.has_ground_truth():
                continue
            metrics.update_by_type(met.avg_type(), met.name, **met(**batch))
        return batch

    def _inference_part(
        self,
        part: str,
        dataloader: torch.utils.data.DataLoader,
    ):
        self.is_train = False
        self.model.eval()
        self.acoustic_model.eval()
        has_ground_truth = dataloader.dataset.has_ground_truth()

        self.evaluation_metrics.reset()
        if self.writer is not None:
            self.writer.set_step(0, mode=part)

        if self.save_path is not None:
            wavs_dir = self.save_path / part / "wavs"
            wavs_dir.mkdir(parents=True, exist_ok=True)
            synth_spectrograms_dir = self.save_path / part / "synth_spectrograms"
            synth_spectrograms_dir.mkdir(parents=True, exist_ok=True)
            audio_generated_spectrograms_dir = self.save_path / part / "audio_generated_spectrograms"
            audio_generated_spectrograms_dir.mkdir(parents=True, exist_ok=True)

        with torch.inference_mode():
            for batch in tqdm(
                dataloader,
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )
                if self.writer is not None:
                    self._log_batch(batch, len(batch["id"]))

                if self.save_path is not None:
                    text_ids = batch["id"]
                    generated_audios = batch["audio_generated"]
                    audio_lengths = batch["audio_generated_length"].tolist()
                    mel_lengths = batch["synth_audio_spectrogram_length"].tolist()
                    synth_spectrograms = batch["synth_audio_spectrogram"]
                    audio_generated_spectrograms = batch["audio_generated_spectrogram"]

                    sample_rate = batch["sample_rate"]

                    for text_id, gen_audio, audio_length, mel_length, synth_spec, audio_gen_spec in zip(
                        text_ids,
                        generated_audios,
                        audio_lengths,
                        mel_lengths,
                        synth_spectrograms,
                        audio_generated_spectrograms,
                        strict=True,
                    ):
                        self._save_audio(
                            gen_audio.detach().cpu()[0, :audio_length].numpy(),
                            wavs_dir / f"{text_id}.wav",
                            sample_rate
                        )
                        self._save_spectrogram(
                            synth_spec[..., :mel_length],
                            synth_spectrograms_dir / f"{text_id}.png",
                        )
                        self._save_spectrogram(
                            audio_gen_spec[..., :mel_length],
                            audio_generated_spectrograms_dir / f"{text_id}.png"
                        )

        logs = self.evaluation_metrics.result()
        if not has_ground_truth:
            for metric in self.metrics["inference"]:
                if metric.needs_ground_true():
                    logs.pop(metric.name, None)
            self.logger.info("%s: no reference transcriptions", part)
        return logs
