"""Verify predictions using the SHA-256 digests of the submitted release."""

import hashlib
import sys
from pathlib import Path


def main():
    directory = Path(sys.argv[1])
    release = Path(__file__).with_name("predictions.sha256")
    for record in release.read_text(encoding="utf-8").splitlines():
        expected, name = record.split()
        if name == "answer_extra.csv" and "--extra" not in sys.argv[2:]:
            continue
        path = directory / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"{path}: expected {expected}, got {actual}")
        print(f"{path}: SHA-256 OK")


if __name__ == "__main__":
    main()
