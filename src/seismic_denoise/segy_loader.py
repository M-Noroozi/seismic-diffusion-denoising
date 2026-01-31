from pathlib import Path
import numpy as np


# Try segyio first, fallback to ObsPy
_USE_OBSPY = False

try:
    import segyio
except Exception:
    _USE_OBSPY = True
    from obspy.io.segy.segy import _read_segy


def normalize_bp_section(g: np.ndarray) -> np.ndarray:
    """
    Standardize and clip a BP2004-style seismic section.
    Output is roughly in [-1, 1].
    """
    m = np.mean(g, keepdims=True)
    s = np.std(g, keepdims=True) + 1e-8

    g = (g - m) / s
    g = np.clip(g, -3.0, 3.0) / 3.0

    return g.astype(np.float32)


def load_single_segy_as_section(path: Path) -> np.ndarray:
    """
    Load a single SEGY file as (ns, ntr) numpy array.
    """
    if not path.exists():
        raise FileNotFoundError(f"SEGY file not found: {path}")

    print(f"[SEGY] Loading: {path}")

    if not _USE_OBSPY:
        with segyio.open(str(path), "r", ignore_geometry=True) as f:
            ntr = f.tracecount
            ns = len(f.trace[0])

            print(f"[SEGY] ns={ns}, ntr={ntr}")

            arr = np.zeros((ns, ntr), dtype=np.float32)

            for i in range(ntr):
                arr[:, i] = f.trace[i]

    else:
        st = _read_segy(str(path), headonly=False)

        all_traces = [tr.data for tr in st.traces]
        arr = np.stack(all_traces, axis=1).astype(np.float32)

        print(f"[SEGY/ObsPy] ns={arr.shape[0]}, ntr={arr.shape[1]}")

    return arr
