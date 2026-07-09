"""Run every GAMES202 offline assignment end-to-end and regenerate results/.

    python run_all.py           # run all
    python run_all.py hw1 hw4   # run a subset
"""
import os
import sys
import runpy
import time

HW = {
    "hw1": "hw1_shadow/run.py",
    "hw2": "hw2_prt/run.py",
    "hw3": "hw3_screenspace/run.py",
    "hw4": "hw4_kulla_conty/run.py",
    "hw5": "hw5_rtrt_denoise/run.py",
}
ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    which = [a.lower() for a in sys.argv[1:]] or list(HW)
    t0 = time.time()
    for key in which:
        if key not in HW:
            print(f"skip unknown '{key}'")
            continue
        print(f"\n===== {key}: {HW[key]} =====")
        runpy.run_path(os.path.join(ROOT, HW[key]), run_name="__main__")
    print(f"\nall requested assignments done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
