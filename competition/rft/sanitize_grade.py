"""Rewrite a ComputeEval grade record for publication without NVIDIA Evaluation Dataset text.

The grade pipeline keeps each released command's stdout/stderr tails, and those tails can echo source lines
of the dataset's test files (tracebacks, assertion messages). The NVIDIA Evaluation Dataset License does not
allow redistributing the dataset in whole or in part, so the published copy keeps every score and timing but
drops the command strings and the captured output. The full record stays in the private run tree.

    python competition/rft/sanitize_grade.py competition/artifacts/compute_eval/grade.json
"""

import argparse
import json
from pathlib import Path

KEEP = ("returncode", "timed_out", "elapsed_s")
NOTE = "build/test commands and captured output are omitted: NVIDIA Evaluation Dataset License"


def sanitize(record):
    """Keep per-candidate scores and timings; drop everything that can quote dataset files."""
    rows = []
    for row in record["rows"]:
        clean = {
            key: row[key]
            for key in ("task_id", "arm", "enable_thinking", "difficulty", "extracted", "compiled", "passed", "reason")
            if key in row
        }
        for stage in ("build", "test"):
            if stage in row:
                clean[stage] = {key: row[stage][key] for key in KEEP if key in row[stage]}
        rows.append(clean)
    return {
        key: record[key] for key in ("candidates", "compiled", "passed", "isolation", "baseline") if key in record
    } | {"note": NOTE, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    for path in map(Path, args.paths):
        record = json.loads(path.read_text())
        path.write_text(json.dumps(sanitize(record), indent=2) + "\n")
        print(f"{path}: {len(record['rows'])} rows, {len(path.read_text())} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
