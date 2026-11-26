
from pathlib import Path
from collections import Counter

dataset = Path("raw_dataset/kitchen_hygiene_monitor")
class_counts = Counter()

for split in ["train", "valid", "test"]:
    label_folder = dataset / split / "labels"

    for file in label_folder.glob("*.txt"):
        for line in file.read_text().splitlines():
            parts = line.split()
            if parts:
                class_counts[int(parts[0])] += 1

print("Class distribution:")

for class_id, count in sorted(class_counts.items()):
    print(f"Class {class_id}: {count} objects")

print("Total objects:", sum(class_counts.values()))
