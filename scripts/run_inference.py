from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rukopys_ocr.submission import generate_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Kaggle OCR submission CSV.")
    parser.add_argument("--input", required=True, help="Directory containing test document images.")
    parser.add_argument("--output", required=True, help="Output submission CSV path.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = generate_submission(args.input, args.output, args.config)
    print(f"Wrote {len(frame)} predictions to {args.output}")


if __name__ == "__main__":
    main()
