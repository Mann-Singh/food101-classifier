import kagglehub
from pathlib import Path

path = Path(kagglehub.dataset_download("dansbecker/food-101"))

source = path / "food-101" / "food-101"
destination = Path("data/food-101")

if not (source / "images").is_dir() or not (source / "meta").is_dir():
    raise RuntimeError("Unexpected dataset structure")

destination.parent.mkdir(parents=True, exist_ok=True)

if not destination.exists() and not destination.is_symlink():
    destination.symlink_to(source.resolve(), target_is_directory=True)

print("Dataset available at:", destination.resolve())