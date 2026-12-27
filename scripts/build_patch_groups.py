"""Group the patches by source photo from the matching evidence, for the grouped split.

    python scripts/build_patch_groups.py

Reads results/leakage/patch_photo_evidence.json and results/leakage/duplicates_evidence.json
(compact copies of the evidence written by the Kaggle analysis run described in the README:
photo hits with a verified score of at least 0.9, and patch pairs with a thumbnail correlation
of at least 0.95) and writes
results/leakage/patch_groups.csv (columns `path,group`), results/leakage/groups_summary.json and
results/leakage/split_overlap.json (for every results/<run>/split.json: class counts per subset
and the number of test patches whose group also occurs in training or validation).

Two patches end up in the same group when they are linked by a chain of:
- a verified match of a patch inside an original photo (full-resolution normalised
  cross-correlation of at least PHOTO_THRESHOLD after a coarse search over six scales),
- two original photos that are near-identical (thumbnail correlation of at least
  PHOTO_DUPLICATE_THRESHOLD and the same aspect ratio),
- two patches that are near-identical up to a flip or rotation (thumbnail correlation of at
  least PATCH_DUPLICATE_THRESHOLD).
A patch with none of these links forms a group of its own. Photos are referred to by their
index in sorted file-name order, because some file names are personal names.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "leakage"
PHOTO_THRESHOLD = 0.98
PHOTO_DUPLICATE_THRESHOLD = 0.995
PATCH_DUPLICATE_THRESHOLD = 0.99


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def main():
    evidence = json.loads((FOLDER / "patch_photo_evidence.json").read_text(encoding="utf-8"))
    duplicates = json.loads((FOLDER / "duplicates_evidence.json").read_text(encoding="utf-8"))
    patches = duplicates["patches"]
    groups = UnionFind()
    matched = set()
    for patch in patches:
        groups.find(("patch", patch))
        for hit in evidence[patch]:
            if hit["verified"] >= PHOTO_THRESHOLD:
                groups.union(("patch", patch), ("photo", hit["photo"]))
                matched.add(patch)
    photo_pairs = [
        p for p in duplicates["photo_pairs"] if p["thumb_corr"] >= PHOTO_DUPLICATE_THRESHOLD
    ]
    for pair in photo_pairs:
        groups.union(("photo", pair["a"]), ("photo", pair["b"]))
    patch_pairs = [
        p for p in duplicates["patch_pairs"] if p["thumb_corr"] >= PATCH_DUPLICATE_THRESHOLD
    ]
    for pair in patch_pairs:
        groups.union(("patch", pair["a"]), ("patch", pair["b"]))

    # Name each group after its smallest member so the file is stable between runs.
    members = defaultdict(list)
    for patch in patches:
        members[groups.find(("patch", patch))].append(patch)
    names = {}
    for index, root in enumerate(sorted(members, key=lambda r: min(members[r]))):
        names[root] = f"g{index:04d}"
    rows = [(patch, names[groups.find(("patch", patch))]) for patch in patches]
    with open(FOLDER / "patch_groups.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["path", "group"])
        writer.writerows(rows)

    sizes = Counter(len(group) for group in members.values())
    mixed = sum(
        1 for group in members.values() if len({path.split("/")[0] for path in group}) > 1
    )
    summary = {
        "thresholds": {
            "photo_match": PHOTO_THRESHOLD,
            "photo_duplicate": PHOTO_DUPLICATE_THRESHOLD,
            "patch_duplicate": PATCH_DUPLICATE_THRESHOLD,
        },
        "num_patches": len(patches),
        "patches_matched_to_a_photo": len(matched),
        "near_identical_patch_pairs": len(patch_pairs),
        "identical_file_pairs": sum(1 for p in patch_pairs if p["identical_file"]),
        "near_identical_photo_pairs": len(photo_pairs),
        "num_groups": len(members),
        "single_patch_groups": sizes.get(1, 0),
        "largest_group": max(len(group) for group in members.values()),
        "groups_with_both_classes": mixed,
        "group_size_counts": {str(size): count for size, count in sorted(sizes.items())},
    }
    (FOLDER / "groups_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    write_split_overlap(dict(rows))


def write_split_overlap(group_of):
    """For every saved split under results/, count class sizes and test patches whose group
    (duplicate or same photo) also has a member in the training or validation part."""
    report = {}
    for split_file in sorted(ROOT.glob("results/*/split.json")):
        splits = json.loads(split_file.read_text(encoding="utf-8"))["splits"]
        names = json.loads(split_file.read_text(encoding="utf-8"))["class_names"]
        groups = {name: {group_of[path] for path in part["paths"]} for name, part in splits.items()}
        entry = {}
        for name, part in splits.items():
            counts = Counter(part["labels"])
            entry[f"{name}_per_class"] = {names[k]: counts[k] for k in sorted(counts)}
        test = splits["test"]["paths"]
        entry["test_with_group_in_train"] = sum(1 for p in test if group_of[p] in groups["train"])
        entry["test_with_group_in_train_or_val"] = sum(
            1 for p in test if group_of[p] in groups["train"] | groups["val"]
        )
        entry["test_size"] = len(test)
        report[split_file.parent.name] = entry
    (FOLDER / "split_overlap.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
