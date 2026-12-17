# downscale_sfincs_daily.py
"""
SFINCS post-processing driver for the PS-CoSMoS "daily" condition.

Same workflow as downscale_sfincs_results.py, but for a single simulation:
no water-year aggregation, no EVA and no return periods. The product is the
maximum over the simulation period (zsmax and extras) from one sfincs_map.nc.

Pipeline:
  1. Read max-over-simulation zsmax (+ extras) from the single SFINCS run.
  2. Build / reuse DEM-pixel -> SFINCS-cell index COG.
  3. Downscale zsmax -> hmax + zsmax GeoTIFFs (face-space dilation then resample).
  4. Remove disconnected flooding via sfincs.bnd.
  5. Map extras (qmax, ...) to DEM using index COG.
  6. Bin depth & VD (qmax) into hazards.
  7. Convert rasters to shapefiles.

Run:
    conda run -n hydromt-sfincs-dev python downscale_sfincs_daily.py
"""

import sys
import time
from pathlib import Path
import os
import numpy as np
import xarray as xr
import xugrid as xu

from hydromt_sfincs import SfincsModel
from hydromt_sfincs.workflows import downscaling
from hydromt_sfincs.workflows.cog import create_index_cog

# If you want live prints in VS Code, uncomment:
# sys.stdout.reconfigure(line_buffering=True)

# -----------------------------------------------------------------------------
# Helper import (relative project structure)
# -----------------------------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
WORKFLOW_DIR = THIS_FILE.parents[1]  # ./workflow
TOOLS_DIR = WORKFLOW_DIR / "01_tools"  # ./workflow/01_tools
sys.path.insert(0, str(TOOLS_DIR))
import ps_cosmos_postprocess_helper as helper  # noqa: E402

# =============================================================================
# CONFIGURATION
# =============================================================================
# --- Inputs ---
# sfincs_root is the single run directory containing sfincs_map.nc
sfincs_root = Path(r"D:\Kai\SFINCS\initial_Kitsap_post-processed_output\slr000_daily")
bnd_file = sfincs_root.parent / "sfincs.bnd"

# DEM + index COG
dem_res = 1  # DEM resolution [m]
dem_file = Path(r"D:\Kai\SFINCS\initial_Kitsap_post-processed_output\Kitsap_DEM\KitsapCo_CoNED_DEMmods_v1.tif")
indices_fn = Path(
    os.path.join(sfincs_root, "downscaled_results_1m", f"indices_{dem_res}m.tif")
)

# Output
output_dir = Path(os.path.join(sfincs_root, "downscaled_results_1m"))
shapefile_dir = Path(os.path.join(sfincs_root, "downscaled_results_1m", "shapefiles"))
domain_stem = f"_{dem_res}m"

# --- Variables ---
extra_vars = ["qmax"]  # e.g., ["qmax", "tmax", "tmax_zs"]
time_dim = "timemax"
face_dim = "nmesh2d_face"

# --- Downscaling ---
downscale_method = "bilinear"  # "raw" | "constant" | "bilinear"
dilation = 0.5  # face-space dilation factor before downscaling
hmin = 0.02  # wet threshold [m] for hmax

# --- Clipping ---
clip_extent = True
clip_polygon = Path(r"D:\Kai\SFINCS\initial_Kitsap_post-processed_output\Kitsap_clip_poly\KitsapCo_ClipPolyDEC_UTM.shp")

# --- Smoothing ---
smoothing = True
smooth_sigma_h = 4  # sigma [pixels] for hmax
smooth_sigma_extras = 22  # sigma [pixels] for extras (e.g., qmax)
smooth_truncate = 4

# --- Hazard binning ---
depth_bins = {
    "ID": np.array([1, 2, 3, 4, 5], dtype="int16"),
    "Category": ["Low", "Medium", "High", "VeryHigh", "Extreme"],
    "Label_ft": ["<0.5", "0.5-1.0", "1.0-3.0", "3.0-5.0", ">5.0"],
    "Label_m": ["<0.15", "0.15-0.3", "0.3-0.9", "0.9-1.5", ">1.5"],
    "D_Min": np.array([-np.inf, 0.1524, 0.3048, 0.9144, 1.524], dtype="float32"),
    "D_Max": np.array([0.1524, 0.3048, 0.9144, 1.524, np.inf], dtype="float32"),
}

qmax_bins = {
    "ID": np.array([1, 2, 3, 4, 5], dtype="int16"),
    "Category": ["Low", "Medium", "High", "VeryHigh", "Extreme"],
    "VD_Label": ["<0.2", "0.2-0.5", "0.5-1.5", "1.5-2.5", ">2.5"],
    "VD_Min": np.array([0.0, 0.2, 0.5, 1.5, 2.5], dtype="float32"),
    "VD_Max": np.array([0.2, 0.5, 1.5, 2.5, np.inf], dtype="float32"),
}

# --- Step toggles ---
run_downscale = True
run_disconnect = True
run_extras = True
run_binning = True
run_shapefiles = True

# Index COG block size
NRMAX = 2000

# =============================================================================
# Run directory + daily output paths
# =============================================================================
sfincs_map_fn = sfincs_root / "sfincs_map.nc"
if not sfincs_map_fn.exists():
    raise RuntimeError(f"No sfincs_map.nc found in {sfincs_root}")

provenance_tag = "daily"


class DailyOutputPaths(helper.OutputPaths):
    """OutputPaths without a return-period token: <name>_daily<domain_stem>.<ext>.

    The inherited helpers (hmax, zsmax, ...) still take an `rp` argument; it is
    ignored here, so pass DAILY.
    """

    def raster(self, name: str, rp=None) -> Path:
        return self.output_dir / f"{name}_daily{self.domain_stem}{self.raster_ext}"

    def raster_smooth(self, name: str, rp=None) -> Path:
        return (
            self.output_dir
            / f"{name}_smooth_daily{self.domain_stem}{self.raster_ext}"
        )

    def vector(self, name: str, rp=None) -> Path:
        return (
            self.shapefile_dir / f"{name}_daily{self.domain_stem}{self.vector_ext}"
        )


DAILY = None  # placeholder for the ignored `rp` argument

paths = DailyOutputPaths(
    output_dir=output_dir,
    shapefile_dir=shapefile_dir,
    domain_stem=domain_stem,
    provenance_tag=provenance_tag,
)
paths.ensure_dirs()

# =============================================================================
# Step 1: Read max-over-simulation fields
# =============================================================================
print(f"\n{'=' * 60}\nStep 1: read simulation maxima\n{'=' * 60}")


def _max_over_time(da: xr.DataArray) -> np.ndarray:
    """Max over the time dim, treating SFINCS fill values (< -100) as NaN."""
    da = da.where(np.isfinite(da) & (da > -100))
    if time_dim in da.dims:
        da = da.max(dim=time_dim, skipna=True)
    return da.values


with xr.open_dataset(sfincs_map_fn, decode_times=False) as ds_map:
    if "zsmax" not in ds_map:
        raise RuntimeError(f"`zsmax` missing in {sfincs_map_fn}")
    daily_fields = {
        v: _max_over_time(ds_map[v]) for v in ["zsmax", *extra_vars] if v in ds_map
    }
    for v in extra_vars:
        if v not in daily_fields:
            print(f"  note: {v} not in {sfincs_map_fn.name}; skipping")
extras_available = [v for v in extra_vars if v in daily_fields]

# Universal provenance tags
base_tags = {
    "condition": "daily",
    "hmin": hmin,
    "domain_stem": domain_stem,
    "produced_by": "downscale_sfincs_daily.py",
    "source_run": sfincs_root.name,
}

# =============================================================================
# Step 2: SFINCS model + index COG
# =============================================================================
print(f"\n{'=' * 60}\nStep 2: SFINCS model + index COG\n{'=' * 60}")

mod = SfincsModel(str(sfincs_root), mode="r")
mod.read()
print(f"  grid type: {mod.grid_type}")

if not indices_fn.exists():
    print(f"  building index COG: {indices_fn}")
    indices_fn.parent.mkdir(parents=True, exist_ok=True)
    create_index_cog(
        mod,
        filename=indices_fn,
        filename_topobathy=dem_file,
        nrmax=NRMAX,
    )
    print("  index COG created")
else:
    print(f"  reuse: {indices_fn}")

# Build quadtree topology template for copy-on-write of the daily faces
if run_downscale:
    print(f"  building topology template from {sfincs_map_fn}")
    _template_ds = xu.open_dataset(sfincs_map_fn)
    zsmax_template = (
        _template_ds["zsmax"].isel(timemax=0).drop_vars("timemax", errors="ignore")
    )

# =============================================================================
# Step 3: Downscale (dilation -> resample)
# =============================================================================
print(f"\n{'=' * 60}\nStep 3: downscale daily maxima ({downscale_method})\n{'=' * 60}")
h_fn = paths.hmax(DAILY)
z_fn = paths.zsmax(DAILY)
if run_downscale:
    daily_zs = daily_fields["zsmax"]
    tmpl_faces = zsmax_template.sizes.get(face_dim)
    if daily_zs.shape[-1] != tmpl_faces:
        raise RuntimeError("face count mismatch between daily zsmax and SFINCS model")

    clip_gdf = helper.load_clip_polygon(clip_polygon) if clip_extent else None

    if h_fn.exists() and z_fn.exists():
        print("  skip daily: outputs exist")
    else:
        t0 = time.time()
        # Re-attach quadtree topology by copying face values into template
        zsmax_uda = zsmax_template.copy(data=daily_zs.astype(zsmax_template.dtype))
        zsmax_uda.name = "zsmax"

        # Face-space dilation prior to resampling
        if downscale_method == "bilinear" and dilation:
            zsmax_uda = downscaling.adjust_zsmax_dilation(zsmax_uda, factor=dilation)

        # Downscale to hmax (subtract DEM, apply hmin)
        downscaling.downscale_floodmap(
            zsmax=zsmax_uda,
            dep=str(dem_file),
            reproj_method="bilinear",
            subtract_dem=True,
            hmin=hmin,
            indices=str(indices_fn),
            floodmap_fn=str(h_fn),
            nrmax=NRMAX,
            gdf_mask=clip_gdf if clip_extent else None,
        )

        # Downscale to zsmax (WSE map)
        downscaling.downscale_floodmap(
            zsmax=zsmax_uda,
            dep=str(dem_file),
            reproj_method="bilinear",
            subtract_dem=False,
            indices=str(indices_fn),
            zsmap_fn=str(z_fn),
            nrmax=NRMAX,
            gdf_mask=clip_gdf if clip_extent else None,
        )

        step_tags = {
            "downscale_method": downscale_method,
            "dilation": dilation if downscale_method == "bilinear" else "",
        }
        helper.stamp_provenance(h_fn, **base_tags, **step_tags, variable="hmax")
        helper.stamp_provenance(z_fn, **base_tags, **step_tags, variable="zsmax")
        print(f"  daily: wrote hmax + zsmax ({time.time() - t0:.1f}s)")

        # Optional smoothing of hmax
        if smoothing:
            h_smooth_fn = paths.hmax_smooth(DAILY)
            print(f"  daily: smoothing {h_smooth_fn.name} (σ={smooth_sigma_h})")
            helper.smooth_raster_gaussian_blockwise(
                in_fn=h_fn,
                out_fn=h_smooth_fn,
                smooth_size=smooth_sigma_h,
                truncate=smooth_truncate,
            )
            helper.stamp_provenance(
                h_smooth_fn,
                **base_tags,
                smoothing=f"gaussian filter (σ={smooth_sigma_h})",
            )
else:
    print("  skipped by toggle")

# =============================================================================
# Step 4: Remove disconnected flooding
# =============================================================================
print(f"\n{'=' * 60}\nStep 4: disconnected-flooding removal\n{'=' * 60}")
if run_disconnect:
    h_in = (
        paths.hmax_smooth(DAILY)
        if (smoothing and paths.hmax_smooth(DAILY).exists())
        else paths.hmax(DAILY)
    )
    h_m = paths.hmax_masked(DAILY)
    z_m = paths.zsmax_masked(DAILY)
    c_fn = paths.connection(DAILY)

    if not h_in.exists():
        print("  skip daily: hmax not found")
    elif h_m.exists() and z_m.exists() and c_fn.exists():
        print("  skip daily: masked outputs exist")
    else:
        t0 = time.time()
        downscaling.remove_disconnected_flooding(
            depth_fn=str(h_in),
            bnd_fn=str(bnd_file),
            hmin=hmin,
            connection_fn=str(c_fn),
            output_fns={str(h_in): str(h_m), str(z_fn): str(z_m)},
        )
        step4_tags = {
            "produced_by_step": "remove_disconnected_flooding",
            "bnd_file": Path(bnd_file).name,
        }
        helper.stamp_provenance(h_m, **base_tags, **step4_tags, variable="hmax_masked")
        helper.stamp_provenance(z_m, **base_tags, **step4_tags, variable="zsmax_masked")
        helper.stamp_provenance(
            c_fn, **base_tags, **step4_tags, variable="connection_mask"
        )
        print(f"  daily: connection + masked rasters ({time.time() - t0:.1f}s)")
else:
    print("  skipped by toggle")

# =============================================================================
# Step 5: Map extras (qmax, tmax, ...) to DEM
# =============================================================================
print(f"\n{'=' * 60}\nStep 5: extras nearest-neighbour mapping\n{'=' * 60}")
if run_extras and extras_available:
    depth_for_mask = (
        paths.hmax_masked(DAILY)
        if paths.hmax_masked(DAILY).exists()
        else paths.hmax(DAILY)
    )
    if not depth_for_mask.exists():
        print("  skip daily: no hmax raster")
    else:
        for v in extras_available:
            out_fn = paths.extra(v, DAILY)
            if out_fn.exists():
                print(f"  skip daily/{v}: exists")
                continue

            t0 = time.time()
            da_face = xr.DataArray(
                daily_fields[v], dims=(face_dim,), name=v
            )
            helper.map_quadtree_to_dem_nearest(
                da_face=da_face,
                indices_fn=indices_fn,
                out_fn=out_fn,
                depth_mask_fn=depth_for_mask,
                hmin=hmin,
            )
            helper.stamp_provenance(
                out_fn,
                **base_tags,
                variable=v,
                source="quadtree_nearest_via_index_cog",
            )

            if smoothing:
                out_smooth = paths.extra_smooth(v, DAILY)
                print(
                    f"  daily/{v}: smoothing {out_smooth.name} (σ={smooth_sigma_extras})"
                )
                helper.smooth_raster_gaussian_blockwise(
                    in_fn=out_fn,
                    out_fn=out_smooth,
                    smooth_size=smooth_sigma_extras,
                    truncate=smooth_truncate,
                )
                helper.stamp_provenance(
                    out_smooth,
                    **base_tags,
                    smoothing=f"gaussian filter (σ={smooth_sigma_extras})",
                )

            print(f"  daily/{v}: wrote {out_fn.name} ({time.time() - t0:.1f}s)")
else:
    print("  skipped by toggle / no extras configured")

# =============================================================================
# Step 6: Hazard binning (depth + qmax)
# =============================================================================
print(f"\n{'=' * 60}\nStep 6: hazard binning (depth + qmax)\n{'=' * 60}")
d_bins_fn = paths.depth_bins(DAILY)
q_bins_fn = paths.qmax_bins(DAILY)
if run_binning:
    h_for_bin = (
        paths.hmax_masked(DAILY)
        if paths.hmax_masked(DAILY).exists()
        else paths.hmax(DAILY)
    )
    c_fn = paths.connection(DAILY)
    if not h_for_bin.exists():
        print("  skip daily: no hmax raster")
    else:
        # Depth bins composite
        if d_bins_fn.exists():
            print("  skip daily/depth_bins: exists")
        elif not c_fn.exists():
            print("  skip daily/depth_bins: connection raster not found")
        else:
            t0 = time.time()
            helper.bin_depth_with_overlays(
                hmax_masked_fn=h_for_bin,
                connection_fn=c_fn,
                dem_fn=dem_file,
                depth_bins=depth_bins,
                out_fn=d_bins_fn,
            )
            helper.stamp_provenance(
                d_bins_fn,
                **base_tags,
                variable="depth_bins_composite",
                source_depth=Path(h_for_bin).name,
                source_connection=Path(c_fn).name,
                source_dem=Path(dem_file).name,
                units="meters",
            )
            print(f"  daily/depth_bins: {d_bins_fn.name} ({time.time() - t0:.1f}s)")

        # qmax bins (VD product)
        q_fn = (
            paths.extra_smooth("qmax", DAILY)
            if (smoothing and paths.extra_smooth("qmax", DAILY).exists())
            else paths.extra("qmax", DAILY)
        )
        if not q_fn.exists():
            print("  skip daily/qmax_bins: qmax raster not available")
        elif q_bins_fn.exists():
            print("  skip daily/qmax_bins: exists")
        else:
            t0 = time.time()
            helper.bin_raster(q_fn, qmax_bins, q_bins_fn)
            helper.stamp_provenance(
                q_bins_fn,
                **base_tags,
                variable="qmax_bins",
                source=Path(q_fn).name,
                units="m2/s",
            )
            print(f"  daily/qmax_bins: {q_bins_fn.name} ({time.time() - t0:.1f}s)")
else:
    print("  skipped by toggle")

# =============================================================================
# Step 7: Shapefile conversion
# =============================================================================
print(f"\n{'=' * 60}\nStep 7: shapefile conversion\n{'=' * 60}")
if run_shapefiles:
    # Extent (Connected/Disconnected)
    extentConn_shp_fn = paths.extent_connected_shapefile(DAILY)
    extentDisConn_shp_fn = paths.extent_disconnected_shapefile(DAILY)
    c_fn = paths.connection(DAILY)

    if extentConn_shp_fn.exists():
        print("  skip daily/extent shapefiles: Connected exists")
    elif extentDisConn_shp_fn.exists():
        print("  skip daily/extent shapefiles: Disconnected exists")
    elif not c_fn.exists():
        print("  skip daily/extent shapefiles: connection raster not found")
    else:
        t0 = time.time()
        helper.export_connectivity_regions(
            raster_file=c_fn,
            connected_shp=extentConn_shp_fn,
            disconnected_shp=extentDisConn_shp_fn,
            connectivity=8,
            min_pixels=30,
            fix_invalid=True,
            simplify_tolerance=2,
            driver="ESRI Shapefile",
        )
        print(
            f"  daily/extent shapefiles: {extentConn_shp_fn.name} & {extentDisConn_shp_fn.name} ({time.time() - t0:.1f}s)"
        )

    # Depth bins polygons (include "LowLying" label for code N+1)
    dbins_shp_fn = paths.depth_shapefile(DAILY)
    if not d_bins_fn.exists():
        print("  skip daily/depth_bins: depth bins raster not available")
    else:
        depth_bins_labels = {
            k: (np.array(v) if isinstance(v, list) else v)
            for k, v in depth_bins.items()
        }
        # Assuming N=5 depth bins -> floodprone code = 6
        depth_bins_labels["ID"] = np.append(depth_bins_labels["ID"], np.int16(6))
        depth_bins_labels["Category"] = list(depth_bins_labels["Category"]) + [
            "LowLying"
        ]
        depth_bins_labels["Label_ft"] = list(depth_bins_labels["Label_ft"]) + ["N/A"]
        depth_bins_labels["Label_m"] = list(depth_bins_labels["Label_m"]) + ["N/A"]
        depth_bins_labels["D_Min"] = np.append(depth_bins_labels["D_Min"], np.nan)
        depth_bins_labels["D_Max"] = np.append(depth_bins_labels["D_Max"], np.nan)

        if dbins_shp_fn.exists():
            print("  skip daily/depth_bins: exists")
        else:
            t0 = time.time()
            helper.raster_to_polygons(
                raster_file=d_bins_fn,
                vector_file=dbins_shp_fn,
                connectivity=8,
                min_pixels=30,
                dissolve=True,
                driver="ESRI Shapefile",
                labels=depth_bins_labels,
                label_key="ID",
                simplify_tolerance=2,
            )
            print(f"  daily/depth_bins: {dbins_shp_fn.name} ({time.time() - t0:.1f}s)")

    # qmax bins polygons
    qbins_shp_fn = paths.qmax_shapefile(DAILY)
    if not q_bins_fn.exists():
        print("  skip daily/qmax_bins: qmax binned raster not available")
    elif qbins_shp_fn.exists():
        print("  skip daily/qmax_bins: exists")
    else:
        t0 = time.time()
        helper.raster_to_polygons(
            raster_file=q_bins_fn,
            vector_file=qbins_shp_fn,
            connectivity=8,
            min_pixels=30,
            dissolve=True,
            driver="ESRI Shapefile",
            labels=qmax_bins,
            label_key="ID",
            simplify_tolerance=1,
        )
        print(f"  daily/qmax_bins: {qbins_shp_fn.name} ({time.time() - t0:.1f}s)")
else:
    print("  skipped by toggle")

print("\nAll steps complete.")
