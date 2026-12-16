#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Timings of an installed axtb wheel on one machine, through `axtb.compute`: caffeine and taxol
(tests/structures), GFN2-xTB and g-xTB 2.0.1, energy + gradient and the default (analytic)
Hessian with its vibrational analysis, on the thread counts of `--threads` (default 1 and
`default`: no `threads` keyword, axtb's own choice; `execution.threads` reports what it ran on). Written for the first Apple silicon
numbers (`results/apple_silicon_0.3.0/`), but nothing in it is specific to macOS.

How it measures: one Python process; per cell one unrecorded warm-up, then `--rounds-eg` (7)
energy + gradient or `--rounds-hess` (3) Hessian calls, each timed as the wall time around
`axtb.compute`; min and median per cell. Default conventions and SCF settings. The 1-minute
load average is recorded before and after (bench/README.md: start below ~1.5 on a laptop).

Usage: python bench/apple_silicon.py --machine "Apple M5 laptop (2025), ..." --wheel "<file name>, <where it came from>" --out result.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import axtb
from axtb import _build
from qcdata import ProgramInput, Structure

STRUCTURES = Path(__file__).resolve().parent.parent / "tests" / "structures"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True, help="the machine, described generically (no host name)")
    ap.add_argument("--wheel", required=True, help="the wheel's file name and where it was built")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds-eg", type=int, default=7)
    ap.add_argument("--rounds-hess", type=int, default=3)
    ap.add_argument("--molecules", default="caffeine,taxol")
    ap.add_argument("--methods", default="gfn2,gxtb-v2.0.1")
    ap.add_argument("--threads", default="1,default", help="thread counts, comma-separated; default = axtb's choice")
    a = ap.parse_args()

    rounds = {"gradient": a.rounds_eg, "hessian": a.rounds_hess}
    result = {
        "machine": a.machine,
        "os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()} {platform.machine()}",
        "cpus": os.cpu_count(),
        "axtb": axtb.__version__,
        "axtb_commit": _build.COMMIT,
        "wheel": a.wheel,
        "python": platform.python_version(),
        "date": datetime.date.today().isoformat(),
        "how": "one Python process; per cell one unrecorded warm-up, then the timed runs of "
        "axtb.compute (wall time around the call); default conventions and SCF settings; "
        "threads_asked null = no threads keyword (axtb's choice), threads_used = execution.threads",
        "load_1min_before": round(os.getloadavg()[0], 2),
        "cells": [],
    }
    for mol in a.molecules.split(","):
        s = Structure.from_xyz((STRUCTURES / f"{mol}.xyz").read_text())
        for method in a.methods.split(","):
            for calctype in ["gradient", "hessian"]:
                for threads in [None if t == "default" else int(t) for t in a.threads.split(",")]:
                    kw = {} if threads is None else {"threads": threads}
                    inp = ProgramInput(
                        program="axtb", calctype=calctype, structure=s, model={"method": method}, keywords=kw
                    )
                    r = axtb.compute(inp)  # warm-up, not recorded
                    times = []
                    for _ in range(rounds[calctype]):
                        t = time.perf_counter()
                        r = axtb.compute(inp)
                        times.append(time.perf_counter() - t)
                    cell = {
                        "molecule": mol,
                        "atoms": len(s.symbols),
                        "method": method,
                        "calctype": calctype,
                        "threads_asked": threads,
                        "threads_used": r.execution.threads,
                        "runs": len(times),
                        "min_s": round(min(times), 5),
                        "median_s": round(statistics.median(times), 5),
                        "energy": r.results.energy,
                    }
                    result["cells"].append(cell)
                    print(json.dumps(cell), file=sys.stderr, flush=True)
    result["load_1min_after"] = round(os.getloadavg()[0], 2)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
