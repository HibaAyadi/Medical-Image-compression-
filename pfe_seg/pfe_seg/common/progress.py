"""Progress/time logging: a line every `interval` seconds while a case is running."""
import threading
import time


def fmt_time(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


class Heartbeat:
    """Context manager. Prints  [clock] label | step | elapsed | ctx  every `interval` seconds."""

    def __init__(self, label, interval=15, ctx=""):
        self.label, self.interval, self.ctx = label, interval, ctx
        self.step = "starting"
        self._stop = threading.Event()
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def set(self, step):
        self.step = step

    def _run(self):
        while not self._stop.wait(self.interval):
            print(f"  [{time.strftime('%H:%M:%S')}] {self.label} | {self.step} | "
                  f"elapsed {fmt_time(time.time() - self._t0)} | {self.ctx}", flush=True)

    def __enter__(self):
        self._t0 = time.time()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)
        return False
