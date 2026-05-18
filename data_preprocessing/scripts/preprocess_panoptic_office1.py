from __future__ import annotations

from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
if str(PREPROCESSING_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_SRC_ROOT))

from preprocess_video_dataset import CANONICAL_SOURCE_KEY, parse_args, run


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv, fixed_source=CANONICAL_SOURCE_KEY)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
