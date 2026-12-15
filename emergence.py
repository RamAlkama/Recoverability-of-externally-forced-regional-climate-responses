import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import glob
import gc
import os

# ============================================================
# SETTINGS
# ============================================================

var = "pr"
file_pattern = "/data/ralkama/CMIP6/pr_hist_ssp245/pr_Amon_*_annual_2deg.nc"

start_year = 1850
end_year = 2100

min_window = 70

threshold_main = 10
thresholds = [1, 3, 5, 10, 30, 50, 75, 100]

output_nc = "PR_ToD_expanding_invSNR_thresholds.nc"
output_png = "PR_ToD_expanding_invSNR_vertical.png"
output_pdf = "PR_ToD_expanding_invSNR_vertical.pdf"

# ============================================================
# FUNCTIONS
# ============================================================

def open_one_member(fname, member_id):
    ds = xr.open_dataset(fname, decode_times=False)

    if var not in ds.data_vars:
        raise ValueError(f"{var} not found in {fname}")

    da = ds[var].astype("float32")

    if "time" in da.dims:
        ntime = da.sizes["time"]
        years = np.arange(start_year, start_year + ntime)

        da = da.assign_coords(time=years)
        da = da.rename({"time": "year"})

    elif "year" in da.dims:
        pass

    else:
        raise ValueError("No time or year dimension found")

    da = da.sel(year=slice(start_year, end_year))
    da = da.expand_dims(member=[member_id])

    return da


def load_all_members():
    files = sorted(glob.glob(file_pattern))

    if len(files) == 0:
        raise ValueError(f"No files found with pattern: {file_pattern}")

    print("Files found:", len(files))

    members = []

    for i, f in enumerate(files):
        try:
            print(f"Opening member {i+1}/{len(files)}:", os.path.basename(f))
            da = open_one_member(f, i)
            members.append(da)

        except Exception as e:
            print("Skipping file:")
            print(f)
            print("Reason:", e)

    if len(members) == 0:
        raise ValueError("No valid members loaded.")

    print("Valid members:", len(members))

    ALL = xr.concat(
        members,
        dim="member",
        coords="minimal",
        compat="override"
    )

    return ALL


def anomaly(da):
    return da - da.mean("year")


def compute_inv_snr_period(ALL_period):
    forced = ALL_period.mean("member")
    forced_anom = anomaly(forced)

    internal = ALL_period - forced

    forced_var = forced_anom.var("year")
    internal_var = internal.var("year").mean("member")

    snr = forced_var / internal_var
    snr = snr.where(snr > 0)

    inv_snr = 1.0 / snr
    inv_snr = inv_snr.where(np.isfinite(inv_snr))

    return inv_snr.astype("float32")


def area_weights(lat):
    return xr.DataArray(
        np.cos(np.deg2rad(lat)),
        coords={"lat": lat},
        dims=["lat"]
    )


def global_area_fraction(mask):
    weights = area_weights(mask.lat)
    weights_2d = weights.broadcast_like(mask)

    valid = np.isfinite(mask)
    weights_valid = weights_2d.where(valid)

    frac = (
        weights_2d.where(mask).sum(("lat", "lon")) /
        weights_valid.sum(("lat", "lon"))
    ) * 100.0

    return float(frac.values)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading annual files with reconstructed year axis...")
ALL = load_all_members()

print(ALL)
print("Data size GB:", ALL.nbytes / 1024**3)
print("Years:", int(ALL.year.min()), "-", int(ALL.year.max()))
print("Members:", ALL.sizes["member"])

# ============================================================
# EXPANDING PERIODS
# 1850-1919, 1850-1920, ..., 1850-2100
# ============================================================

first_end_year = start_year + min_window - 1
end_years = np.arange(first_end_year, end_year + 1)

print("Number of expanding periods:", len(end_years))
print("First period:", start_year, "-", first_end_year)
print("Last period:", start_year, "-", end_year)

# ============================================================
# INITIALIZE OUTPUTS
# ============================================================

template = ALL.isel(member=0, year=0).drop_vars(
    ["member", "year"],
    errors="ignore"
)

first_year_maps = {}

for th in thresholds:
    first_year_maps[th] = xr.full_like(
        template,
        np.nan,
        dtype="float32"
    )

fraction_series = {th: [] for th in thresholds}

# ============================================================
# EXPANDING COMPUTATION
# ============================================================

for y_end in end_years:

    print(f"Processing period {start_year}-{y_end}")

    ALL_period = ALL.sel(year=slice(start_year, y_end))

    inv_snr = compute_inv_snr_period(ALL_period)

    for th in thresholds:
        condition = inv_snr < th

        update_mask = condition & np.isnan(first_year_maps[th])

        first_year_maps[th] = first_year_maps[th].where(
            ~update_mask,
            other=float(y_end)
        )

        fraction_series[th].append(
            global_area_fraction(condition)
        )

    del ALL_period, inv_snr
    gc.collect()

# ============================================================
# FRACTION DATAARRAYS
# ============================================================

fraction_da = {}

for th in thresholds:
    fraction_da[th] = xr.DataArray(
        fraction_series[th],
        coords={"end_year": end_years},
        dims=["end_year"],
        name=f"global_area_fraction_invSNR_lt_{th}"
    )

# ============================================================
# SAVE NETCDF
# ============================================================

ds_out = xr.Dataset()

for th in thresholds:
    ds_out[f"first_end_year_invSNR_lt_{th}"] = first_year_maps[th]
    ds_out[f"global_area_fraction_invSNR_lt_{th}"] = fraction_da[th]

ds_out.attrs["variable"] = var
ds_out.attrs["period"] = f"{start_year}-{end_year}"
ds_out.attrs["minimum_window_years"] = min_window
ds_out.attrs["description"] = (
    "Time of detection based on expanding periods starting in 1850. "
    "Periods are 1850-1919, 1850-1920, ..., 1850-2100. "
    "The reported time coordinate is the final year of the period. "
    "Calendar ignored because files are annual. "
    "Time axis reconstructed as year=1850...2100."
)

ds_out.to_netcdf(output_nc)

print("Saved:", output_nc)

# ============================================================
# FIGURE VERTICAL
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 13
})

fig = plt.figure(figsize=(9, 10))

gs = fig.add_gridspec(
    2,
    1,
    height_ratios=[1.15, 1.0],
    hspace=0.25
)

proj = ccrs.Robinson()
trans = ccrs.PlateCarree()

# ============================================================
# MAP
# ============================================================

ax1 = fig.add_subplot(gs[0, 0], projection=proj)

first_main = first_year_maps[threshold_main]

cmap = plt.cm.viridis.copy()
cmap.set_bad("lightgray")

im = ax1.pcolormesh(
    first_main.lon,
    first_main.lat,
    first_main,
    cmap=cmap,
    vmin=np.nanmin(end_years),
    vmax=np.nanmax(end_years),
    transform=trans
)

ax1.coastlines(linewidth=0.5)

ax1.set_title(
    rf"a | Time of Detectability (ToD) of forced precipitation changes",
    fontweight="bold"
)

ax1.set_xticks([])
ax1.set_yticks([])

cb = plt.colorbar(
    im,
    ax=ax1,
    orientation="horizontal",
    pad=0.05,
    fraction=0.045
)

cb.set_label(rf"ToD $1/SNR < {threshold_main}$")

# ============================================================
# TIME SERIES
# ============================================================

ax2 = fig.add_subplot(gs[1, 0])

for th in thresholds:
    ax2.plot(
        fraction_da[th].end_year,
        fraction_da[th],
        lw=2,
        label=rf"$1/SNR < {th}$"
    )

ax2.set_title(
    "b | Fraction of global area exceeding detectability thresholds",
    fontweight="bold"
)

ax2.set_xlabel("ToD")
ax2.set_ylabel("Global area fraction (%)")

ax2.set_ylim(0, 100)
ax2.grid(True, alpha=0.25)
ax2.legend(frameon=False, ncol=3)

ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# ============================================================
# SAVE FIGURE
# ============================================================

plt.savefig(output_png, dpi=400, bbox_inches="tight")
plt.savefig(output_pdf, bbox_inches="tight")

#plt.show()
plt.close(fig)
