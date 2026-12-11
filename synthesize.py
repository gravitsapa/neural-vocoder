import logging
from pathlib import Path
import json

import hydra
import torch
from hydra.utils import instantiate, to_absolute_path
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.datasets.collate import collate_fn
from src.datasets.data_utils import get_dataloaders
from src.datasets.prompt_dataset import PromptDataset
from src.trainer.synthesizer import Synthesizer
from src.utils.init_utils import set_random_seed


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    text = config.text
    if text is not None and (not isinstance(text, str) or not text.strip()):
        raise ValueError("text must contain non-whitespace characters")

    set_random_seed(config.trainer.seed)
    device = config.trainer.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = Path(to_absolute_path(config.trainer.from_pretrained))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Vocoder checkpoint not found: {checkpoint}")
    config.trainer.from_pretrained = str(checkpoint)

    if text is None:
        dataset_config = config.datasets.test
        dataset_config.dataset_dir = to_absolute_path(dataset_config.dataset_dir)
        dataloaders, batch_transforms = get_dataloaders(config, device)
    else:
        dataset = PromptDataset(
            text=text,
            sample_rate=config.spectrogram_functor.sample_rate,
        )
        dataloaders = {"prompt": DataLoader(dataset, collate_fn=collate_fn)}
        batch_transforms = {}

    save_path = Path(to_absolute_path(config.save_path))
    logger = logging.getLogger(__name__)

    writer_config = config.get("writer")
    writer = None
    if writer_config is not None:
        writer = instantiate(
            writer_config, logger, OmegaConf.to_container(config, resolve=True)
        )

    synthesizer = Synthesizer(
        model=instantiate(config.model).to(device),
        acoustic_model=instantiate(config.acoustic_model).to(device),
        spectrogram_functor=instantiate(config.spectrogram_functor).to(device),
        config=config,
        device=device,
        dataloaders=dataloaders,
        save_path=save_path,
        logger=logger,
        metrics={
            "inference": [
                instantiate(metric) for metric in config.metrics.inference
            ]
        },
        batch_transforms=batch_transforms,
        writer=writer,
    )
    logs = synthesizer.run_inference()
    with (save_path / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(logs, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
