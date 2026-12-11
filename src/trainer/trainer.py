from itertools import islice
from math import log
from random import randint

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    def _prepare_teacher_forced_batch(self, batch):
        mel_lengths = batch["audio_spectrogram_length"]
        predicted = self.acoustic_model.teacher_force(
            batch["text"], batch["audio_spectrogram"], mel_lengths
        )
        hop_length = self.spectrogram_functor.transform.hop_length
        segment_frames = self.segment_size // hop_length
        mel_segments = []
        audio_segments = []
        for mel, wave, frames, samples in zip(
            predicted,
            batch["audio"],
            mel_lengths.tolist(),
            batch["audio_length"].tolist(),
            strict=True,
        ):
            start = randint(0, max(0, frames - segment_frames))
            mel = mel[..., start:min(frames, start + segment_frames)]
            audio_start = start * hop_length
            wave = wave[..., audio_start:min(samples, audio_start + self.segment_size)]
            mel_segments.append(F.pad(mel, (0, segment_frames - mel.shape[-1]), value=log(1e-5)))
            audio_segments.append(F.pad(wave, (0, self.segment_size - wave.shape[-1])))

        batch["audio_spectrogram"] = torch.stack(mel_segments)
        batch["audio"] = torch.stack(audio_segments)
        batch["audio_spectrogram_length"] = torch.full_like(mel_lengths, segment_frames)
        batch["audio_length"] = torch.full_like(batch["audio_length"], self.segment_size)

    def train(self):
        """
        Wrapper around training process to save model on keyboard interrupt.
        """
        try:
            self._train_process()
        except KeyboardInterrupt as e:
            self.logger.info("Saving model on keyboard interrupt")
            self._save_checkpoint(self._last_epoch, save_best=False)
            raise e

    def _train_process(self):
        """
        Full training logic:

        Training model for an epoch, evaluating it on non-train partitions,
        and monitoring the performance improvement (for early stopping
        and saving the best checkpoint).
        """
        not_improved_count = 0
        for epoch in range(self.start_epoch, self.epochs + 1):
            self._last_epoch = epoch
            result = self._train_epoch(epoch)

            # save logged information into logs dict
            logs = {"epoch": epoch}
            logs.update(result)

            # print logged information to the screen
            for key, value in logs.items():
                self.logger.info(f"    {key:15s}: {value}")

            # evaluate model performance according to configured metric,
            # save best checkpoint as model_best
            best, stop_process, not_improved_count = self._monitor_performance(
                logs, not_improved_count
            )

            if epoch % self.save_period == 0 or best:
                self._save_checkpoint(epoch, save_best=best, only_best=True)

            if stop_process:  # early_stop
                break

    def _train_epoch(self, epoch):
        """
        Training logic for an epoch, including logging and evaluation on
        non-train partitions.

        Args:
            epoch (int): current training epoch.
        Returns:
            logs (dict): logs that contain the average loss and metric in
                this epoch.
        """
        self.is_train = True
        self.model.train()
        if torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.train_metrics.reset()
        self.writer.set_step((epoch - 1) * self.epoch_len)
        self.writer.add_scalar("epoch", epoch)
        last_train_metrics = self.train_metrics.result()
        for batch_idx, batch in enumerate(
            tqdm(islice(self.train_dataloader, self.epoch_len), desc="train", total=self.epoch_len)
        ):
            try:
                batch = self.process_batch(
                    batch,
                    metrics=self.train_metrics,
                    now_is_eval=False,
                )
            except torch.cuda.OutOfMemoryError as e:
                if self.skip_oom:
                    self.logger.warning("OOM on batch. Skipping batch.")
                    torch.cuda.empty_cache()  # free some memory
                    continue
                else:
                    raise e

            if batch["loss_is_correct"]:
                self.train_metrics.update_mean("grad_norm", self._get_grad_norm())

            # log current results
            if batch_idx % self.log_step == 0:
                self.writer.set_step((epoch - 1) * self.epoch_len + batch_idx)
                self.logger.debug(
                    "Train Epoch: {} {} Loss disc: {:.6f} Loss gen: {:.6f}".format(
                        epoch, self._progress(batch_idx), batch["discriminator_loss"].item(), batch["generator_loss"].item()
                    )
                )

                for name, last_lr in self.lr_scheduler.get_last_lr().items():
                    self.writer.add_scalar(
                        f"learning_rate_{name}", last_lr[0],
                    )

                self._log_scalars(self.train_metrics)
                self._log_batch(batch, self.media_samples)
                # we don't want to reset train metrics at the start of every epoch
                # because we are interested in recent train metrics
                last_train_metrics = self.train_metrics.result()
                self.train_metrics.reset()
        logs = last_train_metrics
        self.writer.set_step(epoch * self.epoch_len)
        logs.update(self._log_peak_gpu_memory())

        # Run val/test
        for part, dataloader in self.evaluation_dataloaders.items():
            val_logs = self._evaluation_epoch(epoch, part, dataloader)
            logs.update(**{f"{part}_{name}": value for name, value in val_logs.items()})

        return logs

    def _evaluation_epoch(self, epoch, part, dataloader):
        """
        Evaluate model on the partition after training for an epoch.

        Args:
            epoch (int): current training epoch.
            part (str): partition to evaluate on
            dataloader (DataLoader): dataloader for the partition.
        Returns:
            logs (dict): logs that contain the information about evaluation.
        """
        self.is_train = False
        self.model.eval()
        if torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.evaluation_metrics.reset()
        self.writer.set_step(epoch * self.epoch_len, part)
        remaining_media_samples = self.media_samples
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=part, total=len(dataloader)):
                batch = self.process_batch(
                    batch,
                    metrics=self.evaluation_metrics,
                    now_is_eval=True,
                )
                if remaining_media_samples:
                    remaining_media_samples -= self._log_batch(
                        batch, remaining_media_samples
                    )
        self._log_scalars(self.evaluation_metrics)

        logs = self.evaluation_metrics.result()
        logs.update(self._log_peak_gpu_memory())
        return logs

    def process_batch(
        self,
        batch: dict,
        metrics: MetricTracker,
        now_is_eval: bool,
    ) -> dict:
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        if self.acoustic_model is not None:
            if now_is_eval:
                batch.update(self.acoustic_model(text=batch["text"]))
            else:
                self._prepare_teacher_forced_batch(batch)

        generation_batch = batch
        input_lengths = batch["audio_spectrogram_length"]
        if "synth_audio_spectrogram" in batch:
            generation_batch = batch | {
                "audio_spectrogram": batch["synth_audio_spectrogram"]
            }
            input_lengths = batch["synth_audio_spectrogram_length"]
        batch.update(self.model.generate(**generation_batch))
        audio_generated = batch["audio_generated"]
        batch["audio_reference_spectrogram"] = self.spectrogram_functor(
            batch["audio"]
        ).squeeze(1)
        batch["audio_generated_spectrogram"] = self.spectrogram_functor(
            audio_generated
        ).squeeze(1)
        hop_length = self.spectrogram_functor.transform.hop_length
        batch["audio_generated_length"] = (
            input_lengths * hop_length
        ).clamp(max=audio_generated.shape[-1])
        batch["audio_generated_spectrogram_length"] = (
            batch["audio_generated_length"] // hop_length
        ).clamp(max=batch["audio_generated_spectrogram"].shape[-1])

        if now_is_eval:
            for met in self.metrics["inference"]:
                metrics.update_by_type(met.avg_type(), met.name, **met(**batch))
            return batch

        self.optimizer.zero_grad()

        discriminator_output = self.model.discriminate(
            audio=batch["audio"],
            audio_generated=audio_generated.detach(),
        )

        all_disc_losses = self.losses["discriminator"](
            **discriminator_output,
        )
        batch.update(all_disc_losses)

        disc_loss = all_disc_losses["discriminator_loss"]
        disc_loss_is_correct = bool(torch.isfinite(disc_loss).item())
        batch["disc_loss_is_correct"] = disc_loss_is_correct

        if self.is_train and disc_loss_is_correct:
            disc_loss.backward()
            self.optimizer.step("discriminator")
            self.lr_scheduler.step("discriminator")

        if disc_loss_is_correct:
            for loss_name in self.config.writer.loss_names:
                if loss_name in all_disc_losses:
                    metrics.update_mean(loss_name, all_disc_losses[loss_name].item())

        #generator part
        new_discriminator_output = self.model.discriminate(
            **batch
        )

        batch.update(new_discriminator_output)
        all_gen_losses = self.losses["generator"](
            **(batch | {"audio_spectrogram": batch["audio_reference_spectrogram"]})
        )
        batch.update(all_gen_losses)

        gen_loss = all_gen_losses["generator_loss"]
        gen_loss_is_correct = bool(torch.isfinite(gen_loss).item())
        batch["gen_loss_is_correct"] = gen_loss_is_correct
        if self.is_train and gen_loss_is_correct:
            gen_loss.backward()
            self.optimizer.step("generator")
            self.lr_scheduler.step("generator")
            
        if gen_loss_is_correct:
            for loss_name in self.config.writer.loss_names:
                if loss_name in all_gen_losses:
                    metrics.update_mean(loss_name, all_gen_losses[loss_name].item())

        batch["loss_is_correct"] = disc_loss_is_correct and gen_loss_is_correct

        for met in self.metrics["train"]:
            if not met.inference_only():
                metrics.update_by_type(met.avg_type(), met.name, **met(**batch))

        return batch

    def _log_batch(self, batch: dict, limit: int) -> int:
        """Log up to limit examples and return the number logged."""
        count = min(len(batch["id"]), limit)
        for index, entry_id in enumerate(batch["id"][:count]):
            for key in ("audio", "audio_generated"):
                self._log_audio(
                    batch[key], batch[f"{key}_length"], batch["sample_rate"],
                    f"{key}/{entry_id}", index=index,
                )
            self._log_spectrogram(
                batch["audio_spectrogram"], batch["audio_spectrogram_length"],
                f"audio_spectrogram/{entry_id}", index=index,
            )
            self._log_spectrogram(
                batch["audio_generated_spectrogram"], batch["audio_generated_spectrogram_length"],
                f"audio_generated_spectrogram/{entry_id}", index=index,
            )
            if "synth_audio_spectrogram" in batch:
                self._log_spectrogram(
                    batch["synth_audio_spectrogram"], batch["synth_audio_spectrogram_length"],
                    f"synth_audio_spectrogram/{entry_id}", index=index,
                )
                self.writer.add_text(f"text/{entry_id}", batch["text"][index])
        return count
