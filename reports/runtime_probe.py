"""Run with python -B -m reports.runtime_probe in the runtime-only environment."""

import importlib.util
import sys
import time


def main():
    start = time.perf_counter()
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("../app.py", default_timeout=90).run()
    assert not app.exception and len(app.metric) == 3
    cold = time.perf_counter() - start
    next(b for b in app.button if b.label == "Stairs").click().run()
    assert not app.exception
    for name in ("torch", "ultralytics"):
        assert name not in sys.modules and importlib.util.find_spec(name) is None
    print("AppTest cold seconds", cold)
    print("first Stairs CPU ms", app.session_state["prediction"]["ms"])
    print("torch and ultralytics absent")
    print("route distances", [m.value for m in app.metric])
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [
                ("cb", w.DWORD),
                ("faults", w.DWORD),
                ("peak", c.c_size_t),
                ("other", c.c_size_t * 7),
            ]

        counters = Counters()
        get = c.windll.psapi.GetProcessMemoryInfo
        get.argtypes = [w.HANDLE, c.POINTER(Counters), w.DWORD]
        if not get(w.HANDLE(-1), c.byref(counters), c.sizeof(counters)):
            raise c.WinError()
        peak = counters.peak
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    print("peak working set MiB", peak / 2**20)


if __name__ == "__main__":
    main()
