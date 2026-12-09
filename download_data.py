"""Download and unpack a public Yandex Disk ZIP archive."""

import argparse
import json
import shutil
import stat
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


DOWNLOAD_API = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
TIMEOUT = 60


def extract_zip(archive_path: Path, destination: Path) -> None:
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = member.filename.rstrip("/")
            parts = name.split("/")
            if (
                any(
                    not part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
                    for part in parts
                )
                or "\\" in name
                or ":" in name
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe ZIP entry: {member.filename!r}")

            target = destination.joinpath(*parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


def download_data(public_url: str, output_dir: Path, remote_path: str | None = None) -> None:
    output_dir = Path(output_dir).expanduser().absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    params = {"public_key": public_url}
    if remote_path is not None:
        params["path"] = remote_path
    with urlopen(f"{DOWNLOAD_API}?{urlencode(params)}", timeout=TIMEOUT) as response:
        link = json.load(response).get("href")
    if not isinstance(link, str) or urlsplit(link).scheme != "https":
        raise ValueError("Yandex Disk did not return an HTTPS download URL")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dataset-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        archive_path = staging / "dataset.zip"
        extracted = staging / "extracted"
        extracted.mkdir()
        with urlopen(link, timeout=TIMEOUT) as source, archive_path.open("wb") as output:
            shutil.copyfileobj(source, output)
        extract_zip(archive_path, extracted)
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        extracted.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Public Yandex Disk link")
    parser.add_argument("output_dir", type=Path, help="New directory for extracted data")
    parser.add_argument("--path", help="Path to a ZIP file inside a shared folder")
    args = parser.parse_args()

    try:
        download_data(args.url, args.output_dir, args.path)
    except (OSError, ValueError, BadZipFile, RuntimeError, NotImplementedError) as error:
        parser.exit(1, f"Download failed: {error}\n")
    print(f"Dataset extracted to {args.output_dir}")


if __name__ == "__main__":
    main()
