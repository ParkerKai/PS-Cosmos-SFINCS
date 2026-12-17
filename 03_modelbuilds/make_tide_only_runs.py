"""
Make tide-only SFINCS runs ("average conditions") for one model domain.

Python port of the tide-only branch of `create_boundary_synthetic_v11_includes2023.m`
(tide_only = 1), the script used for King and Pierce; a copy is in
matlab_reference/ for reference. Two things differ from it:
  - water level : the Delft3D-FM tide-only signal itself, not the sinusoid
                  MSL + (MHHW - MSL) * sin(2 pi t / 1 day) that King and Pierce
                  used (flavor_tide_only = 2).
  - discharge   : the base flow is the 90th percentile of the full wflow record
                  at each point (exceeded 10 % of the time), not of the run
                  period only. Over a one-week run that would just be the flow
                  of that week.

The script reads the domain's existing inputs and does not change them. Each
sea-level-rise level gets one run at

    <runs_root>/tide_only/SLR<slr>

    <runs_root>/tide_only/SLR000      sfincs.inp, sfincs.bzs, sfincs.dis
    <runs_root>/tide_only/SLR100      ...

  - water level : sfincs.bzs from the tide-only release files
                  <tide_dir>/<slr>/DFM_wl_YYYY.nc. Every point in sfincs.bnd is
                  one of the DFM output stations in those files (the hindcast runs
                  were built that way), so points are matched by location and must
                  coincide within `match_tol_m`.
  - discharge   : sfincs.dis with one constant value per point in sfincs.src.
  - settings    : sfincs.inp is a copy of an existing water-year run
                  (`template_run`), so the physics are the same as in the
                  hindcast. Only the times, the output intervals and the file paths
                  change. All other input files stay where they are and the inp
                  points to them.

The run starts `spinup_days` before the window, and both drivers are ramped up
over that spin-up:
  - water level : tspinup in the inp is set to the spin-up. SFINCS then blends the
                  boundary linearly from zsini to the bzs value
                  (sfincs_boundaries.f90). It does not do this for discharge.
  - discharge   : sfincs.dis itself ramps linearly from 0 at tstart to the base
                  flow at the end of the spin-up, then stays constant.
zsmax is written per day from tstart at 00:00, so post-processing can take the
maximum over the window days only and leave the spin-up out.

Data gaps on K: (checked 2026-12-17): the SLR 025, 050, 100 and 150 files start
on 1941-01-01, and SLR 300 is an exact copy of SLR 000. SLR levels without data
for the window are skipped with a message; a duplicated folder is not detected.

The tide_only folder gets a `tide_only_settings.json` with the values used.
After changing the values, set `overwrite = True`, otherwise the script stops
instead of mixing old and new runs.

Run in the conda env `hydromt-sfincs-dev` (uses xarray, pandas, pyproj, psutil):
    python make_tide_only_runs.py
Then make the SLURM file for <runs_root>/tide_only.
"""

from __future__ import annotations

import json
import os
import re
import time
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

# wflow discharge at the points of sfincs.src, in the same order.
# Snohomish: wflow.nc, Kitsap: sfincs_input_discharge_remap.nc
discharge_file = runs_root / "wflow.nc"
template_run   = "2014"        # water-year run below runs_root whose sfincs.inp is copied

# Tide-only DFM water levels per SLR level (cm, folder names under tide_dir)
tide_dir       = Path(r"K:\20240911_CDFs_Kai\02_waterlevels_tidal")
slr_levels     = ["000", "025", "050", "100", "150", "200", "300"]

# Window agreed by Andy O'Neill and Kai Parker (email 2026-11-18): 6-14 Sep 1940,
# both days included, so the window ends at the start of 15 Sep
window_start   = "1940-09-06 00:00"
window_end     = "1940-09-15 00:00"
spinup_days    = 1.0           # the run starts this many days before window_start; water level
                               # (tspinup) and discharge are ramped up over these days. A longer
                               # spin-up takes in the higher tides of early September

q_quantile     = 0.90          # base flow: this quantile of the full wflow record

dtmaxout       = 86400         # s, daily zsmax so the spin-up days can be dropped
dthisout       = 600           # s
match_tol_m    = 1.0           # max distance between a bnd point and its DFM station
wl_scale       = 10000.0       # file attribute 'ScaleFactor' (not CF): stored value / wl_scale = m
epsg           = 32610         # CRS of sfincs.bnd and sfincs.src
max_ram_gb     = 2.0           # stop if this process uses more (the desktop is shared with model runs)
overwrite      = False         # False skips runs that already exist. Set True after changing
                               # the window, the quantile or the template, so everything is written again
# =============================================================================


def read_inp(fn: Path) -> dict[str, str]:
    """sfincs.inp as an ordered {key: value} dict."""
    inp = {}
    for ln in fn.read_text(encoding="utf-8").splitlines():
        if "=" in ln:
            key, value = ln.split("=", 1)
            # SFINCS uses the first occurrence of a key
            inp.setdefault(key.strip(), value.strip())
    return inp


def write_inp(fn: Path, inp: dict[str, str]) -> None:
    # write_bytes keeps LF line endings when this runs on Windows (the runs go to Linux).
    # Keys are padded to 21 characters, the layout SFINCS inp files normally have
    txt = "".join(f"{k:<21}= {v}\n" for k, v in inp.items())
    fn.write_bytes(txt.encode("utf-8"))


def read_table(fn: Path) -> np.ndarray:
    # ndmin=2 keeps a single-row file two-dimensional
    return np.loadtxt(fn, ndmin=2)


def write_table(fn: Path, t: np.ndarray, data: np.ndarray) -> None:
    """ASCII bzs/dis: time in seconds + one column per point, LF line endings."""
    fmt = ["%.1f"] + ["%.3f"] * data.shape[1]
    with fn.open("w", newline="\n") as f:
        np.savetxt(f, np.column_stack([t, data]), fmt=fmt)


def rel_posix(target: Path, start: Path) -> str:
    """Path of `target` as seen from folder `start`, with forward slashes for the inp."""
    return Path(os.path.relpath(target, start)).as_posix()


def check_ram(where: str) -> None:
    used = psutil.Process().memory_info().rss / 1e9
    if used > max_ram_gb:
        raise MemoryError(f"{used:.1f} GB in use at {where}, above max_ram_gb = {max_ram_gb}")


def tide_files(slr_dir: Path, t0: pd.Timestamp, t1: pd.Timestamp) -> list[Path]:
    """The five-year files DFM_wl_YYYY.nc that overlap [t0, t1]. YYYY is the first year."""
    files = sorted(slr_dir.glob("DFM_wl_*.nc"))
    starts = [int(re.search(r"(\d{4})\.nc$", f.name).group(1)) for f in files]
    ends = starts[1:] + [9999]
    return [f for f, s, e in zip(files, starts, ends) if s <= t1.year and e > t0.year]


def match_stations(ds: xr.Dataset, pts: np.ndarray) -> np.ndarray:
    """Index of the DFM station at each bnd point. Stops if a point has no station."""
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(ds["lon"].values, ds["lat"].values)
    dist = np.hypot(pts[:, 0, None] - x[None, :], pts[:, 1, None] - y[None, :])
    idx, dmin = dist.argmin(axis=1), dist.min(axis=1)
    if dmin.max() > match_tol_m:
        bad = np.flatnonzero(dmin > match_tol_m)
        raise RuntimeError(f"{bad.size} bnd points have no DFM station within {match_tol_m} m "
                           f"(first: point {bad[0] + 1}, {dmin[bad[0]]:.0f} m away)")
    return idx


def read_tide(slr_dir: Path, pts: np.ndarray, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    """Tide-only water level (m NAVD88) at the bnd points from t0 to t1, one column per point.
    Raises ValueError when the files do not cover the period."""
    parts, idx = [], None
    for fn in tide_files(slr_dir, t0, t1):
        with xr.open_dataset(fn) as ds:
            if idx is None:
                idx = match_stations(ds, pts)
            # Read each station once; bnd points that share a station get the same column
            uniq, inv = np.unique(idx, return_inverse=True)
            wl = ds["waterlevel"].isel(station=uniq).sel(time=slice(t0, t1)).load()
            check_ram(fn.name)
            parts.append(pd.DataFrame(wl.values[:, inv] / wl_scale, index=wl["time"].values))
    df = pd.concat(parts).sort_index() if parts else pd.DataFrame()
    df = df[~df.index.duplicated()]
    if df.empty or df.index[0] > t0 or df.index[-1] < t1:
        span = f"{df.index[0]} to {df.index[-1]}" if len(df) else "nothing"
        raise ValueError(f"the files cover {span} of {t0} to {t1}")
    if df.isna().any().any():
        raise ValueError(f"NaN in the water level between {t0} and {t1}")
    return df


def base_flow(fn: Path, src: np.ndarray) -> np.ndarray:
    """q_quantile of the full discharge record at each sfincs.src point, in src order."""
    with xr.open_dataset(fn) as ds:
        q = ds["discharge"].load()
        check_ram(fn.name)
        # Kitsap's remap file stores x and y as their own dims, both in location order
        xq, yq = np.asarray(ds["x"].values, float), np.asarray(ds["y"].values, float)
    if q.sizes["location"] != len(src):
        raise RuntimeError(f"{fn.name} has {q.sizes['location']} locations, sfincs.src has {len(src)}")
    if np.hypot(xq - src[:, 0], yq - src[:, 1]).max() > match_tol_m:
        raise RuntimeError(f"The locations in {fn.name} are not those of sfincs.src, or not in its order")
    return q.quantile(q_quantile, dim="time", skipna=True).values


# =============================================================================
# Main
# =============================================================================
win0, win1 = pd.Timestamp(window_start), pd.Timestamp(window_end)
t0 = win0 - pd.Timedelta(days=spinup_days)
t1 = win1
spinup_s = spinup_days * 86400.0
tfmt = "%Y%m%d %H%M%S"

template_inp = runs_root / template_run / "sfincs.inp"
inp = read_inp(template_inp)
bnd = read_table(runs_root / "sfincs.bnd")[:, :2]
src = read_table(runs_root / "sfincs.src")[:, :2]
print(f"{runs_root.name}: {len(bnd)} bnd points, {len(src)} discharge points, settings from "
      f"{template_run}/sfincs.inp")
print(f"Run {t0} to {t1}: window from {win0}, {spinup_days:g} days spin-up")

# --- Base flow, the same for every SLR level ---
q_base = base_flow(discharge_file, src)
print(f"Base flow (Q{q_quantile * 100:.0f} of {discharge_file.name}): "
      + ", ".join(f"{v:.2f}" for v in q_base[:8]) + (" ..." if len(q_base) > 8 else "") + " m3/s")

# --- Settings: stop if existing runs were made with other values ---
out_root = runs_root / "tide_only"
settings = dict(window_start=window_start, window_end=window_end, spinup_days=spinup_days,
                run_start=str(t0), run_end=str(t1), tide_dir=str(tide_dir),
                discharge_file=str(discharge_file), template_run=template_run,
                q_quantile=q_quantile, base_flow_m3s=[round(float(v), 3) for v in q_base],
                tspinup_s=spinup_s, dtmaxout=dtmaxout, dthisout=dthisout,
                note="zsmax is written per day from run_start; take the maximum from window_start on")
settings_fn = out_root / "tide_only_settings.json"
if out_root.exists() and not overwrite:
    if not settings_fn.exists():
        raise RuntimeError(f"{out_root} exists but has no {settings_fn.name}. "
                           "Set overwrite = True to write it again.")
    if json.loads(settings_fn.read_text(encoding="utf-8")) != settings:
        raise RuntimeError(f"{out_root} was made with other values than the configuration "
                           "has now. Set overwrite = True to write it again.")
out_root.mkdir(exist_ok=True)
settings_fn.write_bytes((json.dumps(settings, indent=2) + "\n").encode("utf-8"))

# --- Per SLR level: bzs, dis, inp ---
missing = []
n_written = 0
t_begin = time.perf_counter()
for islr, slr in enumerate(slr_levels, start=1):
    dst = out_root / f"SLR{slr}"
    if (dst / "sfincs.inp").exists() and not overwrite:
        print(f"[{islr}/{len(slr_levels)}] SLR{slr}  (exists, skipped)")
        continue
    try:
        wl = read_tide(tide_dir / slr, bnd, t0, t1)
    except ValueError as err:
        print(f"[{islr}/{len(slr_levels)}] SLR{slr}  NOT MADE: {err}")
        missing.append(slr)
        continue
    dst.mkdir(parents=True, exist_ok=True)

    # Point every input file of the template back to where it is now
    new_inp = dict(inp)
    for key, value in inp.items():
        fn = runs_root / template_run / value.replace("\\", "/")
        if key.endswith("file") and fn.is_file():
            new_inp[key] = rel_posix(fn.resolve(), dst.resolve())
    # bzs and dis are the two files written into the run folder itself
    new_inp.update(tref=t0.strftime(tfmt), tstart=t0.strftime(tfmt), tstop=t1.strftime(tfmt),
                   tspinup=f"{spinup_s:.0f}", dtmapout=f"{(t1 - t0).total_seconds():.0f}",
                   dtmaxout=str(dtmaxout), dthisout=str(dthisout),
                   bzsfile="sfincs.bzs", disfile="sfincs.dis")

    # Times are seconds after tref (= tstart). Discharge: 0 at tstart, linear up to the
    # base flow at the end of the spin-up, constant after that (SFINCS interpolates linearly)
    write_table(dst / "sfincs.bzs", (wl.index - t0).total_seconds().to_numpy(), wl.to_numpy())
    write_table(dst / "sfincs.dis", np.array([0.0, spinup_s, (t1 - t0).total_seconds()]),
                np.vstack([0.0 * q_base, q_base, q_base]))
    # The inp goes last. Its presence marks the run as complete
    write_inp(dst / "sfincs.inp", new_inp)
    n_written += 1

    elapsed = time.perf_counter() - t_begin
    print(f"[{islr}/{len(slr_levels)}] SLR{slr}  {len(wl)} steps, water level "
          f"{wl.min().min():.2f} to {wl.max().max():.2f} m, elapsed {elapsed / 60:.1f} min")

print(f"Wrote {n_written} tide-only runs in {(time.perf_counter() - t_begin) / 60:.1f} min to {out_root}")
if missing:
    print(f"No tide-only water levels for this period at SLR {', '.join(missing)}: those runs are missing")

# --- Check every run against the template and the configuration ---
print("\nCheck of the runs:")
for slr in slr_levels:
    dst = out_root / f"SLR{slr}"
    if not (dst / "sfincs.inp").exists():
        continue
    new_inp = read_inp(dst / "sfincs.inp")
    problems = [f"{key} = {value} does not exist" for key, value in new_inp.items()
                if key.endswith("file") and not (dst / value).is_file()]
    bzs = read_table(dst / "sfincs.bzs")
    dis = read_table(dst / "sfincs.dis")
    if bzs.shape[1] - 1 != len(bnd):
        problems.append(f"sfincs.bzs has {bzs.shape[1] - 1} columns, sfincs.bnd {len(bnd)} points")
    if bzs[0, 0] != 0.0 or bzs[-1, 0] != (t1 - t0).total_seconds():
        problems.append("sfincs.bzs does not span tstart to tstop")
    if float(new_inp.get("tspinup", 0)) != spinup_s:
        problems.append(f"tspinup is {new_inp.get('tspinup')}, not the spin-up of {spinup_s:.0f} s")
    # 1 mm tolerance: the file is written with three decimals
    if not (np.allclose(dis[0, 1:], 0.0) and np.allclose(dis[1:, 1:], q_base[None, :], atol=1.1e-3)
            and dis[1, 0] == spinup_s):
        problems.append(f"sfincs.dis is not a ramp from 0 to the Q{q_quantile * 100:.0f} base flow "
                        "over the spin-up")
    if problems:
        raise RuntimeError(f"SLR{slr}: " + "; ".join(problems))
    print(f"  SLR{slr} OK: {new_inp['tstart']} to {new_inp['tstop']}, tspinup {new_inp['tspinup']} s, "
          f"mean water level {bzs[:, 1:].mean():.2f} m, subgrid {new_inp.get('sbgfile')}")
