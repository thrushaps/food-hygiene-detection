
from pathlib import Path
import shutil

SOURCE = Path("raw_dataset/kitchen_hygiene_monitor")
DEST = Path("prepared_dataset")

# Original class IDs:
# 1 = gloves
# 2 = hairnet
# New class IDs:
# 0 = gloves
# 1 = hairnet

CLASS_MAP = {
    1: 0,
    2: 1
}

for split in ["train", "valid", "test"]:
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    new_image_dir = DEST / split / "images"
    new_label_dir = DEST / split / "labels"

    new_image_dir.mkdir(parents=True, exist_ok=True)
    new_label_dir.mkdir(parents=True, exist_ok=True)

    for image_path in image_dir.iterdir():
        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        shutil.copy2(image_path, new_image_dir / image_path.name)

        label_path = label_dir / (image_path.stem + ".txt")
        new_label_path = new_label_dir / (image_path.stem + ".txt")

        new_lines = []

        if label_path.exists():
            for line in label_path.read_text().splitlines():
                parts = line.split()

                if not parts:
                    continue

                old_id = int(parts[0])

                if old_id in CLASS_MAP:
                    parts[0] = str(CLASS_MAP[old_id])
                    new_lines.append(" ".join(parts))

        new_label_path.write_text("\n".join(new_lines))

# Create the new dataset configuration
yaml_content = """train: train/images
val: valid/images
test: test/images

nc: 2
names: ['gloves', 'hairnet']
"""

(DEST / "data.yaml").write_text(yaml_content)

print("Dataset preparation completed!")
print("New dataset: prepared_dataset")
print("Classes: gloves, hairnet")



from pathlib import Path

dataset = Path("prepared_dataset")

for split in ["train", "valid", "test"]:
    images = list((dataset / split / "images").glob("*"))
    labels = list((dataset / split / "labels").glob("*.txt"))

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))