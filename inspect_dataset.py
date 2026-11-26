
from pathlib import Path
from collections import Counter

dataset = Path("prepared_dataset")

for split in ["train", "valid", "test"]:
    label_dir = dataset / split / "labels"

    class_counts = Counter()
    empty_labels = 0
    invalid_lines = 0

    for label_file in label_dir.glob("*.txt"):
        lines = label_file.read_text().splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line in lines:
            parts = line.split()

            try:
                class_id = int(parts[0])
                if class_id not in [0, 1] or len(parts) != 5:
                    invalid_lines += 1
                    continue

                class_counts[class_id] += 1

            except (ValueError, IndexError):
                invalid_lines += 1

    print(f"\n{split.upper()}")
    print("Gloves (class 0):", class_counts[0])
    print("Hairnet (class 1):", class_counts[1])
    print("Empty label files:", empty_labels)
    print("Invalid annotation lines:", invalid_lines)
