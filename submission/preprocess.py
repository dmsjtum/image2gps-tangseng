"""Standalone leaderboard preprocessor. No training-data filtering or GPS features."""
from pathlib import Path
import csv
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

def _column(names, aliases):
    for key in aliases:
        if key in names:
            return key
    raise KeyError(f'Expected one of {aliases}; got {names}')

def prepare_data(csv_path: str):
    path = Path(csv_path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        image_col = _column(names, ['image_path', 'filepath', 'image', 'path', 'file_name'])
        lat_col = _column(names, ['Latitude', 'latitude', 'lat'])
        lon_col = _column(names, ['Longitude', 'longitude', 'lon'])
        rows = list(reader)
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
    ])
    X, y = [], []
    for i, row in enumerate(rows):
        image_path = Path(row[image_col])
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        try:
            with Image.open(image_path) as image:
                image = ImageOps.exif_transpose(image).convert('RGB')
                X.append(transform(image))
            y.append([float(row[lat_col]), float(row[lon_col])])
        except Exception as exc:
            # Never silently skip, drop or reorder a test row.
            raise RuntimeError(f'Cannot prepare CSV row {i + 2}: {image_path}') from exc
    return X, torch.tensor(y, dtype=torch.float64).reshape(-1, 2)
