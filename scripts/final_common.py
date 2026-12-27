"""Shared settings of the final (E-028+) pipeline: year-specific load, curtailment fix, full test year 2023."""
import sys, pathlib, time, warnings; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); warnings.filterwarnings("ignore")
import numpy as np
from gdo.system import make_system
from gdo.data import DayData
TD = ROOT / "data" / "teacher_v2"; OUT = ROOT / "results" / "final"
TD.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
def over(budget): return time.time() - T0 > budget
def teacher_jobs(data):
    """Same budget for every feeder: 40 clean days, the same 40 with DART noise, 90 further clean days (train years)."""
    tr = data.split("train"); a = np.random.default_rng(7).choice(tr, 40, replace=False)
    b = np.random.default_rng(11).permutation(np.setdiff1d(tr, a))[:90]
    return [("clean", int(d)) for d in a] + [("dart", int(d)) for d in a] + [("extra", int(d)) for d in b]
