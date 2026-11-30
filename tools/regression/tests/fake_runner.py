#!/usr/bin/env python3
import json
import sys
import time
from pathlib import Path


def main() -> int:
    case = json.loads(Path(sys.argv[1]).read_text())
    mode = case["fixture_mode"]
    if mode == "timeout":
        time.sleep(60)
    Path("actual.jsonl").write_text("".join(json.dumps(row) + "\n" for row in case["fixture_outputs"]))
    Path("loaded_libraries.txt").write_text(case["fixture_library"])
    if mode != "incomplete":
        Path("events.jsonl").write_text('{"stage":"COMPLETE"}\n')
    return 7 if mode == "exit_failure" else 0


if __name__ == "__main__":
    sys.exit(main())
