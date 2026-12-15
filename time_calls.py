"""Time the OneHot calls an example makes: how the response times on the Cookbook's pages were measured.

    python time_calls.py triage-an-inbox/triage.py 60
    python time_calls.py --repeat 8 guard-your-agent/guard.py

Runs the example as usual, but one call at a time, then prints two medians for each model. The first is the whole
HTTPS call from this machine, network included, so yours depends on where you call from. The second is the part
OneHot spent on the request, as each answer reports it in `timing_ms`, which is the same wherever you are.
"""
import runpy
import statistics
import sys
import time
from collections import defaultdict
from concurrent import futures
from pathlib import Path

import sqwishai

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TIMES, SERVER = defaultdict(list), defaultdict(list)
_decide = sqwishai.OneHot.decide


def timed(self, *args, **kwargs):
    start = time.perf_counter()
    answer = _decide(self, *args, **kwargs)  # a call that fails raises here and isn't counted
    model = kwargs.get("model") or answer.get("model", "default model")
    TIMES[model].append((time.perf_counter() - start) * 1000)
    SERVER[model].append(sum(answer.get("timing_ms", {}).values()))
    return answer


def main():
    args, repeat = sys.argv[1:], 1
    if args[:1] == ["--repeat"]:
        repeat, args = int(args[1]), args[2:]
    sqwishai.OneHot.decide = timed
    common.ThreadPoolExecutor = lambda workers: futures.ThreadPoolExecutor(1)
    sys.argv = args
    for _ in range(repeat):
        runpy.run_path(args[0], run_name="__main__")
    print("\nResponse time, one call at a time:")
    for model, ms in TIMES.items():
        ms.sort()
        print(f"   {model:<14} median {statistics.median(ms):.0f} ms from this machine (90% under {ms[int(0.9 * (len(ms) - 1))]:.0f} ms), "
              f"{statistics.median(SERVER[model]):.0f} ms of it inside OneHot, {len(ms)} calls")


if __name__ == "__main__":
    main()
