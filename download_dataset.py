"""Download the university's reduced PetImages dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import shutil

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
URL = "https://storage.googleapis.com/ai-fundamentals/data/petsimages.zip"


def dataset_ready(root: Path) -> bool:
    return all(
        (root / split / label).is_dir()
        and any(p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
                for p in (root / split / label).iterdir())
        for split in ("train", "val") for label in ("Cat", "Dog")
    )


def download_dataset() -> None:
    target = ROOT / "PetImages"
    if dataset_ready(target):
        print("Dataset already exists.")
        return
    if target.exists():
        raise RuntimeError("PetImages is incomplete. Move or rename it before retrying.")

    with TemporaryDirectory(dir=ROOT) as temporary:
        temp = Path(temporary)
        archive = temp / "petsimages.zip"
        with requests.get(URL, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with archive.open("wb") as out, tqdm(
                total=total or None, desc="Downloading", unit="B", unit_scale=True
            ) as progress:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        out.write(chunk)
                        progress.update(len(chunk))
        extracted = temp / "extracted"
        extracted.mkdir()
        with ZipFile(archive) as zip_file:
            for member in tqdm(zip_file.infolist(), desc="Extracting"):
                destination = (extracted / member.filename).resolve()
                if not destination.is_relative_to(extracted.resolve()):
                    raise ValueError("Unsafe archive path")
                zip_file.extract(member, extracted)
        candidate = extracted / "PetImages"
        if not dataset_ready(candidate):
            candidate = extracted
        if not dataset_ready(candidate):
            raise ValueError("The downloaded archive does not contain the expected dataset structure.")
        shutil.move(str(candidate), str(target))
    print("Dataset downloaded and extracted successfully.")


if __name__ == "__main__":
    download_dataset()
