from itertools import islice

import torch
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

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
                self._log_batch(batch_idx, batch)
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
        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch,
                    metrics=self.evaluation_metrics,
                    now_is_eval=True,
                )
            self.writer.set_step(epoch * self.epoch_len, part)
            self._log_scalars(self.evaluation_metrics)
            self._log_batch(
                batch_idx, batch, part
            )  # log only the last batch during inference

        logs = self.evaluation_metrics.result()
        self.writer.set_step(epoch * self.epoch_len, part)
        logs.update(self._log_peak_gpu_memory())
        return logs

    def process_batch(
        self,
        batch: dict,
        metrics: MetricTracker,
        now_is_eval: bool,
    ) -> dict:
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        batch.update(self.model.generate(**batch))
        audio_generated = batch["audio_generated"]
        batch["audio_reference_spectrogram"] = self.spectrogram_functor(
            batch["audio"]
        ).squeeze(1)
        batch["audio_generated_spectrogram"] = self.spectrogram_functor(
            audio_generated
        ).squeeze(1)
        hop_length = self.spectrogram_functor.transform.hop_length
        batch["audio_generated_length"] = (
            batch["audio_spectrogram_length"] * hop_length
        ).clamp(max=audio_generated.shape[-1])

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

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        index = torch.randint(len(batch["id"]), ()).item()
        entry_id = batch["id"][index]
        for key in ("audio", "audio_generated"):
            self.log_audio(
                batch[key], batch[f"{key}_length"], batch["sample_rate"],
                f"{key}/{entry_id}", index=index,
            )
        self.log_spectrogram(
            batch["audio_spectrogram"], batch["audio_spectrogram_length"],
            f"audio_spectrogram/{entry_id}", index=index,
        )
        self.log_spectrogram(
            batch["audio_generated_spectrogram"], batch["audio_spectrogram_length"],
            f"audio_generated_spectrogram/{entry_id}", index=index,
        )
