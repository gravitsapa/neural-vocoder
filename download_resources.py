import argparse
from pathlib import Path

import gdown
import nltk
from huggingface_hub import snapshot_download


def download_file(url, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    temporary = output.with_name(output.name + ".part")
    if not gdown.download(url, str(temporary)):
        raise RuntimeError("Cannot download")
    if not temporary.is_file():
        raise RuntimeError("Not a file")
    temporary.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint-url",
        default="https://drive.google.com/uc?id=1tnxq5FJWKU6-oyFb3LBGxsPk6FfyOyPf",
    )
    parser.add_argument("--output", type=Path, default=Path("saved/model_best.pth"))
    parser.add_argument(
        "--acoustic-model",
        default="espnet/fastspeech2_conformer",
        help="Hugging Face model repository used by the acoustic model.",
    )

    args = parser.parse_args()

    if not args.checkpoint_url:
        parser.error("Provide --checkpoint-url")
    download_file(args.checkpoint_url, args.output)
    snapshot_download(repo_id=args.acoustic_model)
    nltk.download(
        ["cmudict", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"],
        raise_on_error=True,
    )


if __name__ == "__main__":
    main()
