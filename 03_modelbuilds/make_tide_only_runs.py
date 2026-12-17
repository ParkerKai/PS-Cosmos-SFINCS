"""
Make tide-only SFINCS runs ("average conditions") for one model domain.

Python version of the tide-only branch of the King/Pierce MATLAB script
`create_boundary_synthetic_v11_includes2023.m` (tide_only = 1), with two changes:
  - the water level is the Delft3D-FM tide-only signal itself, not the MSL +
    (MHHW - MSL) sinusoid that King/Pierce used (flavor_tide_only = 2);
  - the base flow is the 90th percentile of the full wflow record at each
    discharge point, not of the run period only.

Water level: tide-only DFM output of the data release,
    K:\\20240911_CDFs_Kai\\02_waterlevels_tidal\\<SLR>\\DFM_wl_YYYY.nc
Every point in the domain's sfincs.bnd is one of the DFM output stations in
those files (the full hindcast runs were built that way), so the points are
matched by location and must coincide within `match_tol_m`.

Discharge: one constant value per point in sfincs.src, the 90th percentile of the
wflow series (exceeded 10 % of the time), the same statistic as King/Pierce.

One run per sea-level-rise level, next to the existing water-year runs:
    <runs_root>/tide_only/SLR000/sfincs.inp, sfincs.bzs, sfincs.dis
All other input files stay where they are; the new inp points to them.
Settings are taken from an existing water-year run (`template_inp`) so the
physics are identical to the hindcast runs. Only times, output intervals and
file paths change.

The run starts `spinup_days` before the window so the rivers can fill. zsmax is
written per day (dtmaxout = 86400 from tstart at 00:00), so post-processing can
take the maximum over the window days only and leave the spin-up out.

Run in the conda env `hydromt-sfincs-dev` (xarray, pyproj, psutil):
    python make_tide_only_runs.py
Then make the SLURM file for <runs_root>/tide_only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import xarray as xr
from pyproj import Transformer

# =============================================================================
# CONFIGURATION
# =============================================================================
runs_root      = Path(r"p:\CoSMoS_PS\10_Kitsap\20260526_improve_scripts\2026-05-14-Snohomish")
discharge_file = runs_root / "wflow.nc"     # Kitsap: runs_root / "sfincs_input_discharge_remap.nc"
template_inp   = runs_root / "2014" / "sfincs.inp"   # an existing water-year run: physics settings

tide_dir       = Path(r"K:\20240911_CDFs_Kai\02_waterlevels_tidal")
slr_levels     = ["000", "025", "050", "100", "150", "200", "300"]   # cm, folder names under tide_dir

# Window agreed by Andy O'Neill and Kai Parker (email 2026-11-18): 6-14 Sep 1940, both days included.
window_start   = "1940-09-06 00:00"
window_end     = "1940-09-15 00:00"     # exclusive end, so 14 Sep is complete
spinup_days    = 3.0                    # run starts this many days before window_start

q_quantile     = 0.90                   # base flow: 90th percentile of the full wflow record

dtmaxout       = 86400                  # s, daily zsmax so the spin-up days can be dropped
dthisout       = 600                    # s
match_tol_m    = 1.0                    # max distance between a bnd point and its DFM station
scale          = 10000.0                # file attribute 'ScaleFactor' (not CF): stored value / scale = m
epsg           = 32610                  # CRS of sfincs.bnd and sfincs.src
max_ram_gb     = 2.0                    # abort if this process uses more (desktop is shared with model runs)
overwrite      = False
# =============================================================================


def check_ram(where: str) -> None:
    used = psutil.Process().memory_info().rss / 1e9
    if used > max_ram_gb:
        raise MemoryError(f"{used:.1f} GB in use at {where}, above max_ram_gb = {max_ram_gb}")


def read_inp(fn: Path) -> dict[str, str]:
    """sfincs.inp as an ordered {key: value} dict."""
    inp = {}
    for ln in fn.read_text(encoding="utf-8").splitlines():
        if "=" in ln:
            key, value = ln.split("=", 1)
            inp.setdefault(key.strip(), value.strip())   # SFINCS uses the first occurrence
    return inp


def write_inp(fn: Path, inp: dict[str, str]) -> None:
    # write_bytes keeps LF line endings on Windows (the runs go to Linux)
    fn.write_bytes("".join(f"{k:<21}= {v}\n" for k, v in inp.items()).encode("utf-8"))


def write_table(fn: Path, t_sec: np.ndarray, values: np.ndarray) -> None:
    """SFINCS ASCII time series: seconds after tref, then one column per point."""
    lines = [f"{t:.1f} " + " ".join(f"{v:.3f}" for v in row) for t, row in zip(t_sec, values)]
    fn.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def tide_files(slr_dir: Path, t0: pd.Timestamp, t1: pd.Timestamp) -> list[Path]:
    """The five-year files DFM_wl_YYYY.nc that overlap [t0, t1]."""
    files = sorted(slr_dir.glob("DFM_wl_*.nc"))
    starts = [int(re.search(r"(\d{4})\.nc$", f.name).group(1)) for f in files]
    ends = starts[1:] + [9999]
    return [f for f, s, e in zip(files, starts, ends) if s <= t1.year and e > t0.year]


def match_stations(ds: xr.Dataset, pts: np.ndarray) -> np.ndarray:
    """Index of the DFM station at each bnd point; stops if any point has no station."""
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(ds["lon"].values, ds["lat"].values)
    dist = np.hypot(pts[:, 0, None] - x[None, :], pts[:, 1, None] - y[None, :])
    idx, dmin = dist.argmin(axis=1), dist.min(axis=1)
    if dmin.max() > match_tol_m:
        bad = np.flatnonzero(dmin > match_tol_m)
        raise ValueError(f"{bad.size} bnd points have no DFM station within {match_tol_m} m "
                         f"(first: point {bad[0] + 1}, {dmin[bad[0]]:.0f} m)")
    return idx


def read_tide(slr_dir: Path, pts: np.ndarray, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    """Tide-only water level (m NAVD88) at the bnd points, t0..t1, one column per point."""
    parts, idx = [], None
    for f in tide_files(slr_dir, t0, t1):
        with xr.open_dataset(f) as ds:
            if idx is None:
                idx = match_stations(ds, pts)
            # read each station once, then repeat for bnd points that share a station
            uniq, inv = np.unique(idx, return_inverse=True)
            wl = ds["waterlevel"].isel(station=uniq).sel(time=slice(t0, t1)).load()
            check_ram(f.name)
            parts.append(pd.DataFrame(wl.values[:, inv] / scale, index=wl["time"].values))
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    # the SLR 025-150 files on K: start on 1941-01-01, not 1940-01-01
    if df.empty or df.index[0] > t0 or df.index[-1] < t1:
        span = f"{df.index[0]} - {df.index[-1]}" if len(df) else "nothing"
        raise ValueError(f"SLR{slr_dir.name}: tide-only files cover {span} of {t0} - {t1}")
    if df.isna().any().any():
        raise ValueError(f"SLR{slr_dir.name}: NaN in the tide-only water level for {t0} - {t1}")
    return df


def base_flow(fn: Path, src: np.ndarray) -> np.ndarray:
    """q_quantile of the full discharge record at each sfincs.src point, in src order."""
    with xr.open_dataset(fn) as ds:
        q = ds["discharge"].load()
        check_ram(fn.name)
        # the location order in the discharge file must follow sfincs.src
        # (Kitsap's remap file stores x and y as their own dims, both in location order)
        xq, yq = np.asarray(ds["x"].values, float), np.asarray(ds["y"].values, float)
    if q.sizes["location"] != len(src):
        raise ValueError(f"{fn.name} has {q.sizes['location']} locations, sfincs.src has {len(src)}")
    if np.hypot(xq - src[:, 0], yq - src[:, 1]).max() > match_tol_m:
        raise ValueError(f"locations in {fn.name} are not in sfincs.src order")
    return q.quantile(q_quantile, dim="time", skipna=True).values


def main() -> None:
    win0, win1 = pd.Timestamp(window_start), pd.Timestamp(window_end)
    t0 = win0 - pd.Timedelta(days=spinup_days)
    t1 = win1
    fmt = "%Y%m%d %H%M%S"

    bnd = np.loadtxt(runs_root / "sfincs.bnd", ndmin=2)[:, :2]
    src = np.loadtxt(runs_root / "sfincs.src", ndmin=2)[:, :2]
    print(f"{runs_root.name}: {len(bnd)} bnd points, {len(src)} discharge points")
    print(f"run {t0} - {t1} (window from {win0}, {spinup_days:g} days spin-up)")

    q90 = base_flow(discharge_file, src)
    print(f"base flow Q{q_quantile * 100:.0f}: " + ", ".join(f"{v:.2f}" for v in q90[:8])
          + (" ..." if len(q90) > 8 else "") + " m3/s")

    # the template sits one level below runs_root; the new runs two levels
    base_inp = read_inp(template_inp)
    out_root = runs_root / "tide_only"
    missing = []

    for slr in slr_levels:
        run_dir = out_root / f"SLR{slr}"
        if (run_dir / "sfincs.inp").exists() and not overwrite:
            print(f"  SLR{slr}: exists, skipped (set overwrite = True to rebuild)")
            continue
        try:
            wl = read_tide(tide_dir / slr, bnd, t0, t1)
        except ValueError as err:
            print(f"  SLR{slr}: NOT BUILT, {err}")
            missing.append(slr)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)

        t_sec = (wl.index - t0).total_seconds().to_numpy()
        write_table(run_dir / "sfincs.bzs", t_sec, wl.to_numpy())
        # constant discharge: two rows, start and end of the run
        write_table(run_dir / "sfincs.dis", np.array([0.0, (t1 - t0).total_seconds()]), np.vstack([q90, q90]))

        inp = {}
        for k, v in base_inp.items():
            inp[k] = "../" + v if v.startswith("../") else v   # shared inputs one level further up
        inp.update(tref=t0.strftime(fmt), tstart=t0.strftime(fmt), tstop=t1.strftime(fmt),
                   dtmaxout=str(dtmaxout), dthisout=str(dthisout),
                   dtmapout=str(int((t1 - t0).total_seconds())),
                   bzsfile="sfincs.bzs", disfile="sfincs.dis")
        write_inp(run_dir / "sfincs.inp", inp)
        print(f"  SLR{slr}: {len(wl)} steps, water level {wl.min().min():.2f} to {wl.max().max():.2f} m")

    settings = dict(window_start=window_start, window_end=window_end, spinup_days=spinup_days,
                    run_start=str(t0), run_end=str(t1), slr_levels=slr_levels,
                    tide_dir=str(tide_dir), discharge_file=str(discharge_file),
                    template_inp=str(template_inp), q_quantile=q_quantile,
                    base_flow_m3s=[round(float(v), 3) for v in q90], dtmaxout=dtmaxout,
                    note="zsmax is daily from run_start; take the maximum from window_start on")
    (out_root / "tide_only_settings.json").write_bytes(json.dumps(settings, indent=2).encode("utf-8"))
    print(f"done: {out_root}")
    if missing:
        print(f"no tide-only data for this period at SLR {', '.join(missing)}: those runs are missing")


if __name__ == "__main__":
    main()
