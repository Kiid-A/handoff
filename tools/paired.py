"""Summarize synchronized ready-input measurements only, in paired rounds."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

def paired(path):
    data = json.loads((path/"run.json").read_text())
    if data["status"] != "ready_and_metadata_measured":
        raise ValueError("requires a successful benchmark run")
    measurements = {}
    with (path/"samples.csv").open() as src:
        for row in csv.DictReader(src):
            if row["phase"] != "ready":
                continue
            slot = measurements.setdefault((row["case"],row["direction"]), {})
            i, t = int(row["round"]), float(row["us"])
            if i in slot or not np.isfinite(t) or t <= 0:
                raise ValueError("duplicate round or invalid timing")
            slot[i] = t
    for case in ("shared","interleaved") + (("striped16",) if data["args"]["extra"] else ()):
        q, kv = (measurements[case, direction] for direction in ("QSAG", "GSAG"))
        if set(q) != set(range(50)) or set(q) != set(kv):
            raise ValueError("incomplete paired timing")
        diff = [kv[i] - q[i] for i in range(50)]
        print(case, "GSAG-QSAG us P25/P50/P75:", *np.round(np.percentile(diff, [25,50,75]),3))

if __name__ == "__main__":
    paired(Path(sys.argv[1]))
