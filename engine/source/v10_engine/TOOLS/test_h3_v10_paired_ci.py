from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("h3_v10_ci_test",ROOT/"TOOLS"/"h3_v10_paired_ci.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def main():
    # Cluster 10 contributes three events; cluster 20 contributes one.
    x=np.asarray([1.0,2.0,3.0,9.0]);hh=np.asarray([10,10,10,20])
    point,lo1,hi1,d1=mod.paired_cluster_ci(x,hh,seed=2026111002,reps=1000)
    point2,lo2,hi2,d2=mod.paired_cluster_ci(x,hh,seed=2026111002,reps=1000)
    assert point==3.75
    assert (lo1,hi1)==(lo2,hi2) and np.array_equal(d1,d2)
    assert len(d1)==1000 and lo1<=point<=hi1
    print("PASS H3 V10 paired household bootstrap: event weighted, paired, deterministic seed")
    return 0

if __name__=="__main__":raise SystemExit(main())
