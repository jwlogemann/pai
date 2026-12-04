import numpy as np
from pathlib import Path
from PIL import Image, ImageOps

DATA_DIR = Path("train") # path to training data
CLASSES = ["mc", "ds"]   # cat types
SIZE = 96 # crop to 96x96
EXTS = {".jpg", ".jpeg", ".png"}
OUTPUT_DIR = Path("output") #outputs resized images here, these are not used
OUTPUT_CODES = {"mc": "mc", "ds": "ds"}


def load_and_resize_img(path, size):
    """Load image as a cropped and resized square grayscale image. Resize to 'size' and centre crop to size x size, return numpy array"""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("L")   #Load graysacale image
    width, height = img.size
    scale = size / min(width, height) #determine scaling factor
    new_width, new_height = max(size, round(width * scale)), max(size, round(height * scale)) #calc new witdth and height
    img = img.resize((new_width, new_height), Image.LANCZOS)
    left, top = (new_width - size) // 2, (new_height - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return np.asarray(img, dtype=np.uint8)[..., None]


def save_example(path, cls, index, example_dir=OUTPUT_DIR, size=SIZE):
    """Sla het plaatje op als size x size grayscale PNG in example/<mc|ds>/.
    Het nummer in de bestandsnaam is de rijindex in X."""
    out_dir = example_dir / OUTPUT_CODES[cls]
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(load_and_resize_img(path, size)[..., 0])
    img.save(out_dir / f"{index:03d}_{path.stem}.png")


def build_dataset(data_dir=DATA_DIR, classes=CLASSES, size=SIZE):
    images, labels, paths = [], [], []
    for label, cls in enumerate(classes):
        for path in sorted((data_dir / cls).iterdir()):
            if path.suffix.lower() not in EXTS:
                continue
            save_example(path, cls, index=len(images))
            images.append(load_and_resize_img(path, size))
            labels.append(label)
            paths.append(str(path))
    return np.stack(images), np.array(labels, dtype=np.int64), np.array(paths)

if __name__ == "__main__":
    # load and process dataset
    images, labels, paths = build_dataset()
    np.savez("cats_96.npz", images=images, labels=labels, paths=paths)
    print(images.shape, images.dtype, np.bincount(labels))