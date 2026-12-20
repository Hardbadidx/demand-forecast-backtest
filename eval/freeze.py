"""Record SHA-256 hashes of the files that decide every forecast and score.

Run once, after dev tuning and before the held-out set was written. run_holdout.py and a
test refuse to run if any of these files has changed since.
"""
import hashlib

from common import EVAL, ROOT

FROZEN_FILES = ["forecastbt/data.py", "forecastbt/metrics.py", "forecastbt/models.py",
                "forecastbt/backtest.py", "forecastbt/config.py"]


def file_hash(rel):
    data = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")  # same hash on Windows checkouts
    return hashlib.sha256(data).hexdigest()


def current_hashes():
    return {rel: file_hash(rel) for rel in FROZEN_FILES}


def recorded_hashes():
    out = {}
    for line in (EVAL / "FROZEN.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            h, rel = line.split(maxsplit=1)
            out[rel] = h
    return out


def main():
    lines = ["# SHA-256 of the files frozen after dev tuning, before the held-out set was written."]
    lines += [f"{h}  {rel}" for rel, h in current_hashes().items()]
    (EVAL / "FROZEN.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
