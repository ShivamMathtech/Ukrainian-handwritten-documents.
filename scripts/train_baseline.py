from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize RUKOPYS JSONL annotations for planning.")
    parser.add_argument("--annotations", required=True, help="Path to train.jsonl or silver.jsonl.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotation_path = Path(args.annotations)
    region_types: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    rows = 0

    with annotation_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows += 1
            record = json.loads(line)
            annotations = record.get("annotations", record.get("regions", []))
            for annotation in annotations:
                region_types[annotation.get("region_type", "unknown")] += 1
                languages[annotation.get("language", "unknown")] += 1

    print(f"Documents: {rows}")
    print("Region types:")
    for name, count in region_types.most_common():
        print(f"  {name}: {count}")
    print("Languages:")
    for name, count in languages.most_common():
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
