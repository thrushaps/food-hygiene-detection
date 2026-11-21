
from pathlib import Path

# Dataset folder
dataset_path = Path("dataset")

# Original class IDs:
# 0 = apron
# 1 = gloves
# 2 = hairnet
# 3 = mask

# New class IDs:
# 0 = gloves
# 1 = hairnet

for split in ["train", "valid", "test"]:
    labels_folder = dataset_path / split / "labels"

    updated = 0
    removed = 0

    for file in labels_folder.glob("*.txt"):
        new_lines = []

        for line in file.read_text().splitlines():
            parts = line.split()

            if not parts:
                continue

            class_id = int(parts[0])

            if class_id == 1:
                parts[0] = "0"
                new_lines.append(" ".join(parts))
            elif class_id == 2:
                parts[0] = "1"
                new_lines.append(" ".join(parts))
            else:
                removed += 1

        file.write_text(
            "\n".join(new_lines) + ("\n" if new_lines else "")
        )
        updated += 1

    print(f"{split}: {updated} files processed")

print("Label conversion completed!")
