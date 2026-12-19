from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def load_section(path, cfg=None) -> Tuple[np.ndarray, dict]:
    """Load a SEGY (or .npy for tests) file as (ns, ntr).  Returns (array, meta).
    meta = {dt_s: float|None, shot_slices: [(start, end), ...]}"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    tps = getattr(cfg, "traces_per_shot", 1201)

    if path.suffix == ".npy":
        arr = np.load(path).astype(np.float32)
        return arr, {"dt_s": None, "shot_slices": fixed_shot_slices(arr.shape[1], tps)}

    ffid = None
    dt_s = None
    try:
        import segyio

        with segyio.open(str(path), "r", ignore_geometry=True) as f:
            raw = f.trace.raw[:]                      # (ntr, ns)
            try:
                dt_s = float(segyio.tools.dt(f)) * 1e-6
            except Exception:
                dt_s = None
            try:
                ffid = np.asarray(f.attributes(segyio.TraceField.FieldRecord)[:])
            except Exception:
                ffid = None
        arr = np.ascontiguousarray(np.asarray(raw, dtype=np.float32).T)
        del raw
    except ImportError:
        from obspy.io.segy.segy import _read_segy

        st = _read_segy(str(path), headonly=False)
        arr = np.stack([tr.data for tr in st.traces], axis=1).astype(np.float32)
        try:
            ffid = np.array([tr.header.original_field_record_number for tr in st.traces])
            dt_s = st.binary_file_header.sample_interval_in_microseconds * 1e-6
        except Exception:
            pass

    ns, ntr = arr.shape
    slices = slices_from_ffid(ffid, ntr) if ffid is not None else None
    if slices is None:
        slices = fixed_shot_slices(ntr, tps)
        print(f"[SEGY] FFID header not usable -> splitting into fixed {tps}-trace shots")
    print(f"[SEGY] ns={ns} ntr={ntr} dt={dt_s} shots={len(slices)} "
          f"(traces/shot: min={min(e - s for s, e in slices)}, max={max(e - s for s, e in slices)})")
    return arr, {"dt_s": dt_s, "shot_slices": slices}


def fixed_shot_slices(ntr: int, tps: int) -> List[Tuple[int, int]]:
    return [(s, min(s + tps, ntr)) for s in range(0, ntr, tps)]


def slices_from_ffid(ffid: np.ndarray, ntr: int) -> Optional[List[Tuple[int, int]]]:
    ffid = np.asarray(ffid)
    if ffid.shape[0] != ntr:
        return None
    change = np.flatnonzero(np.diff(ffid) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [ntr]])
    if len(starts) < 2 or len(np.unique(ffid)) != len(starts):   # all-equal or non-contiguous FFIDs -> unusable
        return None
    return list(zip(starts.tolist(), ends.tolist()))
