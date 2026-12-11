import warnings

import comet_ml # need to import before torch
import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="train_hifi_gan_v1")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    if config.trainer.get("teacher_forcing", False):
        instance_transforms = config.datasets.train.get("instance_transforms") or {}
        batch_transforms = config.transforms.batch_transforms.get("train") or {}
        if "audio" in instance_transforms or "audio" in batch_transforms:
            raise ValueError(
                "Teacher forcing requires full utterances. Disable train audio transforms in the config."
            )
        segment_size = config.transforms.instance_transforms.train.audio.length
        acoustic_model = instantiate(config.acoustic_model).to(device)
    else:
        acoustic_model = None
        segment_size = None

    dataloaders, batch_transforms = get_dataloaders(config, device)
    epoch_len = config.trainer.get("epoch_len")
    steps_per_epoch = len(dataloaders["train"]) if epoch_len is None else epoch_len
    if steps_per_epoch <= 0:
        raise ValueError("Training requires at least one batch per epoch")
    config.lr_scheduler.generator.steps_per_epoch = steps_per_epoch

    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, OmegaConf.to_container(config, resolve=True))

    # build model architecture, then print to console
    model = instantiate(config.model).to(device)
    logger.info(model)

    # get function handles of loss and metrics
    losses = {name: instantiate(loss).to(device) for name, loss in config.losses.items()}
    spectrogram_functor = instantiate(config.spectrogram_functor).to(device)

    metrics = {"train": [], "inference": []}
    for metric_type in ["train", "inference"]:
        for metric_config in config.metrics.get(metric_type, []):
            metrics[metric_type].append(instantiate(metric_config))

    # build optimizer, learning rate scheduler
    optimizer = instantiate(config.optimizer, model=model)
    lr_scheduler = instantiate(config.lr_scheduler, optimizers=optimizer)

    trainer = Trainer(
        model=model,
        losses=losses,
        metrics=metrics,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        spectrogram_functor=spectrogram_functor,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        acoustic_model=acoustic_model,
        segment_size=segment_size,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    try:
        trainer.train()
    finally:
        close_writer = getattr(writer, "close", None)
        if close_writer is not None:
            close_writer()


if __name__ == "__main__":
    main()
