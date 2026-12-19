"""Write a small synthetic multi-shot SEGY (hyperbolic reflections) used for smoke tests."""
import sys
import numpy as np
import segyio


def make(path, n_shots=14, ntr=64, ns=256, dt_us=8000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(ns) * dt_us * 1e-6
    spec = segyio.spec()
    spec.format = 5
    spec.samples = list(np.arange(ns) * dt_us / 1000.0)
    spec.tracecount = n_shots * ntr
    f0 = 25.0
    with segyio.create(str(path), spec) as f:
        k = 0
        for s in range(n_shots):
            ev = [(rng.uniform(0.3, 1.8), rng.uniform(1500, 3500), rng.uniform(0.5, 1.0)) for _ in range(8)]
            for i in range(ntr):
                x = (i - ntr // 2) * 12.5
                tr = np.zeros(ns, np.float32)
                for t0, v, a in ev:
                    tt = np.sqrt(t0 ** 2 + (x / v) ** 2)
                    a_ = (np.pi * f0 * (t - tt)) ** 2
                    tr += a * (1 - 2 * a_) * np.exp(-a_)
                f.header[k] = {segyio.TraceField.FieldRecord: 1000 + s, segyio.TraceField.TRACE_SAMPLE_INTERVAL: dt_us,
                               segyio.TraceField.TRACE_SAMPLE_COUNT: ns}
                f.trace[k] = tr
                k += 1


if __name__ == "__main__":
    make(sys.argv[1])
