"""Run the pipeline: python3 pipeline/build.py [extract]

With 'extract' the photos are read again first; samples that are already stored keep their numbers.
"""

import os
import subprocess
import sys

import cfg

EXTRACT = ["page", "rows", "words", "brackets", "autosel"]
BUILD = ["mkfont", "mathfont", "mfix", "specimen", "check", "charts", "preview"]


def main():
    layout = cfg.layout()
    skip = {name for name, key in (("words", "WORDS"), ("brackets", "BRACKETS")) if not layout[key]}
    have_samples = os.path.exists(os.path.join(cfg.PROJ, "data", "samples.pkl"))
    env = dict(os.environ, PYTHONUTF8="1")  # the log contains letters of every alphabet
    steps = (EXTRACT if "extract" in sys.argv or not have_samples else []) + BUILD
    for step in steps:
        if step not in skip:
            print("=====", step, flush=True)
            subprocess.run([sys.executable, os.path.join(cfg.CODE, step + ".py")], check=True, env=env)


if __name__ == "__main__":
    main()
