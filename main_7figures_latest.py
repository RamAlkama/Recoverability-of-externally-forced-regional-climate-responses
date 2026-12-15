#!/usr/bin/env python3
"""Reproduce the seven main figures of Predicting when and where climate change becomes robustly detectable."""
import argparse
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def figure1():
    import xarray as xr
    import numpy as np
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import glob
    import pandas as pd
    from scipy.stats import gaussian_kde, pearsonr

    # ============================================================
    # SETTINGS
    # ============================================================

    start, end = 1940, 2014

    models = [
        "CESM2-LE", "CanESM5", "GISS-E2-1-G", "MIROC6",
        "MPI-ESM1-2-LR", "ACCESS-ESM1-5", "IPSL-CM6A-LR",
        "NorCPM1", "CNRM-CM6-1", "MIROC-ES2L"
    ]

    obs_file = "era5_pr_1940_2025Regrid2d.nc"
    bootstrap_file = "bootstrap_results.txt"

    robust_threshold = 0.90
    np.random.seed(42)

    # ============================================================
    # FUNCTIONS
    # ============================================================

    def preprocess(da):
        da = da.copy()

        if "time" in da.dims:
            da["year"] = da["time"].dt.year
            da = da.swap_dims({"time": "year"})
            da = da.sel(year=slice(start, end))
        elif "year" in da.dims:
            da = da.sel(year=slice(start, end))
        else:
            raise ValueError("No time or year dimension found")

        return da


    def pearson_p(x, y):
        return pearsonr(x, y)[1]


    def clean_vals(da):
        vals = da.values.flatten()
        vals = vals[np.isfinite(vals)]
        return vals


    def load_ensmean(model_name):
        files = sorted(glob.glob(f"pr_Amon_{model_name}_*_annual_2deg_period.nc"))
        ds_list = []

        for i, f in enumerate(files):
            try:
                pr = xr.open_dataset(f)["pr"]
                pr = preprocess(pr)
                pr = pr.expand_dims(member=[i])
                ds_list.append(pr)
            except Exception as e:
                print("Skipping:", f, e)

        if len(ds_list) == 0:
            raise ValueError(f"No valid files for {model_name}")

        ens = xr.concat(ds_list, dim="member", coords="minimal", compat="override")
        return ens.mean("member"), len(ds_list)


    def load_rest_ensmean(model_name):
        files = sorted(glob.glob("pr_Amon_*_annual_2deg_period.nc"))
        ds_list = []

        for i, f in enumerate(files):
            if model_name not in f:
                try:
                    pr = xr.open_dataset(f)["pr"]
                    pr = preprocess(pr)
                    pr = pr.expand_dims(member=[i])
                    ds_list.append(pr)
                except Exception as e:
                    print("Skipping rest:", f, e)

        if len(ds_list) == 0:
            raise ValueError(f"No valid rest files for {model_name}")

        ens = xr.concat(ds_list, dim="member", coords="minimal", compat="override")
        return ens.mean("member")


    def load_all_reference():
        files = sorted(glob.glob("pr_Amon_*_annual_2deg_period.nc"))
        ds_list = []

        for i, f in enumerate(files):
            try:
                pr = xr.open_dataset(f)["pr"]
                pr = preprocess(pr)
                pr = pr.expand_dims(member=[i])
                ds_list.append(pr)
            except Exception as e:
                print("Skipping reference:", f, e)

        if len(ds_list) == 0:
            raise ValueError("No valid files for full reference")

        ens = xr.concat(ds_list, dim="member", coords="minimal", compat="override")
        return ens.mean("member"), ens, len(ds_list)


    def weighted_mean(fields, weights):
        out = None
        total_w = 0

        for field, w in zip(fields, weights):
            out = field * w if out is None else out + field * w
            total_w += w

        return out / total_w


    def significance_pval(da, ref):
        return xr.apply_ufunc(
            pearson_p,
            da,
            ref,
            input_core_dims=[["year"], ["year"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )


    # ============================================================
    # FULL REFERENCE
    # ============================================================

    print("Building full reference...")
    REF_ALL, ENS_ALL, nref = load_all_reference()
    print("Reference members:", nref)

    # ============================================================
    # PANEL A — RANDOM SINGLE MEMBER VS FULL REFERENCE
    # ============================================================

    print("Computing panel a...")

    all_files = sorted(glob.glob("pr_Amon_*_annual_2deg_period.nc"))
    random_file = all_files[np.random.randint(0, len(all_files))]
    print("Random member:", random_file)

    single = xr.open_dataset(random_file)["pr"]
    single = preprocess(single)

    single, ref_a = xr.align(single, REF_ALL, join="inner")

    corr_a = xr.corr(single, ref_a, dim="year")
    pval_a = significance_pval(single, ref_a)
    vals_a = clean_vals(corr_a)

    # ============================================================
    # ERA5 VS FULL REFERENCE
    # ============================================================

    print("Computing ERA5...")

    obs = xr.open_dataset(obs_file)["tp"]
    obs = preprocess(obs)

    obs, ref_obs = xr.align(obs, REF_ALL, join="inner")

    corr_obs = xr.corr(obs, ref_obs, dim="year")
    vals_obs = clean_vals(corr_obs)

    # ============================================================
    # KDE ENVELOPE OF ALL SINGLE MEMBERS
    # ============================================================

    print("Computing KDE envelope for all individual members...")

    xgrid = np.linspace(-1, 1, 400)
    all_member_kdes = []

    for m in range(len(ENS_ALL.member)):
        print("single KDE", m + 1, "/", len(ENS_ALL.member))

        member = ENS_ALL.isel(member=m)
        member, ref_m = xr.align(member, REF_ALL, join="inner")

        corr_m = xr.corr(member, ref_m, dim="year")
        vals_m = clean_vals(corr_m)

        if len(vals_m) > 10 and np.nanstd(vals_m) > 0:
            all_member_kdes.append(gaussian_kde(vals_m)(xgrid))

    all_member_kdes = np.array(all_member_kdes)

    kde_member_min = np.nanmin(all_member_kdes, axis=0)
    kde_member_max = np.nanmax(all_member_kdes, axis=0)
    kde_member_mean = np.nanmean(all_member_kdes, axis=0)

    # ============================================================
    # PANEL B — ENSEMBLE-MEAN COHERENCE
    # + KDE ENVELOPE OF THE 10 MODEL ENSEMBLE MEANS
    # ============================================================

    print("Computing panel b and model-mean KDE envelope...")

    corr_b_list = []
    weights = []

    sigpos_b_weighted = None
    total_weight = 0

    model_mean_kdes = []

    for model in models:
        print("Model:", model)

        ds, nbr = load_ensmean(model)
        ref = load_rest_ensmean(model)

        ref, ds = xr.align(ref, ds, join="inner")

        corr_b_model = xr.corr(ds, ref, dim="year")
        pval_b_model = significance_pval(ds, ref)

        corr_b_list.append(corr_b_model)
        weights.append(nbr)

        vals_model = clean_vals(corr_b_model)

        if len(vals_model) > 10 and np.nanstd(vals_model) > 0:
            model_mean_kdes.append(gaussian_kde(vals_model)(xgrid))

        sigpos_b = ((corr_b_model > 0) & (pval_b_model < 0.05)).astype(float)

        if sigpos_b_weighted is None:
            sigpos_b_weighted = sigpos_b * nbr
        else:
            sigpos_b_weighted = sigpos_b_weighted + sigpos_b * nbr

        total_weight += nbr

    corr_b = weighted_mean(corr_b_list, weights)
    vals_b = clean_vals(corr_b)

    robust_b_fraction = sigpos_b_weighted / total_weight
    mask_b_not_robust = robust_b_fraction < robust_threshold

    model_mean_kdes = np.array(model_mean_kdes)

    kde_model_min = np.nanmin(model_mean_kdes, axis=0)
    kde_model_max = np.nanmax(model_mean_kdes, axis=0)
    kde_model_mean = np.average(model_mean_kdes, axis=0, weights=weights)

    # ============================================================
    # PANEL D — BOOTSTRAP RESULTS
    # ============================================================

    boot = pd.read_csv(
        bootstrap_file,
        sep=r"\s+",
        comment="#",
        names=["n_members", "mean_corr", "std_corr", "p5", "p95"]
    )

    # ============================================================
    # FIGURE
    # ============================================================

    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "figure.titlesize": 14
    })

    fig = plt.figure(figsize=(14.5, 9))

    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.0, 0.95],
        width_ratios=[1, 1],
        hspace=0.28,
        wspace=0.18
    )

    proj = ccrs.Robinson()
    trans = ccrs.PlateCarree()

    cmap = "RdBu_r"
    vmin, vmax = -0.8, 0.8

    # ============================================================
    # PANEL A — SINGLE REALIZATION
    # ============================================================

    ax_a = fig.add_subplot(gs[0, 0], projection=proj)

    im_a = ax_a.pcolormesh(
        corr_a.lon,
        corr_a.lat,
        corr_a,
        transform=trans,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    not_sig_a = pval_a > 0.05

    ax_a.contourf(
        corr_a.lon,
        corr_a.lat,
        not_sig_a,
        levels=[0.5, 1],
        colors="none",
        hatches=["///"],
        transform=trans
    )

    ax_a.coastlines(linewidth=0.6)
    ax_a.set_title("a | Single realization", fontweight="bold")
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    for spine in ax_a.spines.values():
        spine.set_edgecolor("0.45")
        spine.set_linewidth(2)

    # ============================================================
    # PANEL B — ENSEMBLE-MEAN COHERENCE
    # ============================================================

    ax_b = fig.add_subplot(gs[0, 1], projection=proj)

    im_b = ax_b.pcolormesh(
        corr_b.lon,
        corr_b.lat,
        corr_b,
        transform=trans,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    ax_b.contourf(
        corr_b.lon,
        corr_b.lat,
        mask_b_not_robust,
        levels=[0.5, 1],
        colors="none",
        hatches=["///"],
        transform=trans
    )

    ax_b.coastlines(linewidth=0.6)
    ax_b.set_title("b | Ensemble-mean coherence", fontweight="bold")
    ax_b.set_xticks([])
    ax_b.set_yticks([])

    for spine in ax_b.spines.values():
        spine.set_edgecolor("red")
        spine.set_linewidth(2)

    # shared colorbar for maps
    cbar = fig.colorbar(
        im_b,
        ax=[ax_a, ax_b],
        orientation="horizontal",
        fraction=0.045,
        pad=0.06,
        extend="both"
    )
    cbar.set_label("Correlation")
    cbar.set_ticks([-0.8, -0.4, 0, 0.4, 0.8])

    # ============================================================
    # PANEL C — KDE DISTRIBUTIONS
    # ============================================================

    ax_c = fig.add_subplot(gs[1, 0])

    kde_single_chosen = gaussian_kde(vals_a)(xgrid)
    kde_obs = gaussian_kde(vals_obs)(xgrid)

    # Individual realization envelope
    ax_c.fill_between(
        xgrid,
        kde_member_min,
        kde_member_max,
        color="0.86",
        alpha=0.9,
        label="Individual-member envelope"
    )

    ax_c.plot(
        xgrid,
        kde_member_mean,
        color="silver",
        lw=2.3,
        ls="--",
        label="Mean individual-member KDE"
    )

    ax_c.plot(
        xgrid,
        kde_single_chosen,
        color="silver",
        lw=2.2,
        label="Selected realization"
    )

    # 10-model ensemble-mean envelope
    ax_c.fill_between(
        xgrid,
        kde_model_min,
        kde_model_max,
        color="red",
        alpha=0.18,  linewidth=0,  edgecolor="none",
        label="10-model ensemble-mean envelope")

    ax_c.plot( xgrid, kde_model_mean,color="red",lw=2.8,label="Mean ensemble-mean KDE")

    ax_c.plot(xgrid, kde_obs, color="black",lw=2.5, ls=":", label="ERA5")

    ax_c.axvline(0, color="black", lw=1)

    ax_c.set_xlim(-1, 1)
    ax_c.set_xlabel("Correlation")
    ax_c.set_ylabel("Probability density")
    ax_c.set_title("c | Distribution of spatial correlations", fontweight="bold")

    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    ax_c.legend(frameon=False, ncol=1, loc="upper left")

    # ============================================================
    # PANEL D — BOOTSTRAP EMERGENCE
    # ============================================================

    ax_d = fig.add_subplot(gs[1, 1])

    poly= ax_d.fill_between(boot["n_members"], boot["p5"],  boot["p95"],
        color="0.75", alpha=0.6,linewidth=0,  edgecolor="none", label="5–95%")
    poly.set_edgecolor("none")

    ax_d.plot(boot["n_members"],boot["mean_corr"],color="black",lw=2.8,label="Mean")

    #ax_d.plot(boot["n_members"], boot["p5"], color="0.35", lw=1.2)
    #ax_d.plot(boot["n_members"], boot["p95"], color="0.35", lw=1.2)

    ax_d.axhline(0.7, color="black", ls="--", lw=2)

    ax_d.text(
        boot["n_members"].max() * 0.82,
        0.715,
        "r = 0.7",
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom"
    )

    above = boot[boot["p5"] >= 0.7]

    if len(above) > 0:
        nopt_global = above["n_members"].iloc[0]

        ax_d.axvline(nopt_global,color="black",ls=":",lw=2)

        ax_d.text(nopt_global, 0.05,rf"$N_{{req}}$ ≈ {int(nopt_global)}",
            rotation=90, color="black", ha="right", va="bottom", fontweight="bold",fontsize=12   )

    ax_d.set_xlabel("Number of ensemble members")
    ax_d.set_ylabel("Correlation with full response")
    ax_d.set_title("d | Emergence with ensemble size", fontweight="bold")

    ax_d.set_ylim(0, 1)

    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    ax_d.legend(frameon=False, loc="lower right")

    # ============================================================
    # SAVE
    # ============================================================

    plt.tight_layout(rect=[0, 0, 1, 1])

    plt.savefig(
        "Figure1.png",
        dpi=400,
        bbox_inches="tight"
    )

    plt.savefig(
        "Figure1.pdf",
        bbox_inches="tight"
    )

    plt.close("all")

def figure2():
    import xarray as xr
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.colors as colors
    import cartopy.crs as ccrs
    import glob

    # ============================================================
    # SETTINGS
    # ============================================================

    cmap_nopt = "viridis_r"
    cmap_snr = "viridis"

    start, end = 1940, 2014

    nopt_file = "pr_Nreq_bootstrap_Percentile5_r0.7.nc"
    r_threshold = 0.7

    # ============================================================
    # FUNCTIONS
    # ============================================================

    def preprocess(ds):
        ds["year"] = ds["time"].dt.year
        ds = ds.swap_dims({"time": "year"})
        return ds.sel(year=slice(start, end))

    def anomaly(da):
        return da - da.mean("year")

    def load_all():
        files = sorted(glob.glob("pr_Amon_*historical*.nc"))

        ds_list = []

        for i, f in enumerate(files):
            try:
                pr = xr.open_dataset(f)["pr"]
                pr = preprocess(pr)
                pr = pr.expand_dims(member=[i])
                ds_list.append(pr)
            except Exception as e:
                print("Skipping:", f, e)

        if len(ds_list) == 0:
            raise ValueError("No files found.")

        return xr.concat(ds_list, dim="member", coords="minimal", compat="override")

    # ============================================================
    # LOAD DATA
    # ============================================================

    print("Loading ensemble...")
    ALL = load_all()
    print("Ensemble shape:", ALL.shape)

    # ============================================================
    # FORCED / INTERNAL VARIANCE
    # ============================================================

    forced = ALL.mean("member")
    forced = anomaly(forced)

    internal = ALL - ALL.mean("member")

    forced_var = forced.var("year")
    internal_var = internal.var("year").mean("member")

    snr = forced_var / internal_var

    # ============================================================
    # LOAD NOPT
    # ============================================================

    opt = xr.open_dataset(nopt_file)["optimal_members"]

    opt, snr = xr.align(opt, snr, join="inner")

    # ============================================================
    # FLATTEN
    # ============================================================

    N = opt.values.flatten()
    SNR = snr.values.flatten()

    mask = np.isfinite(N) & np.isfinite(SNR) & (SNR > 0) & (N > 0)

    N = N[mask]
    SNR = SNR[mask]

    inv_snr = 1.0 / SNR

    mask2 = np.isfinite(inv_snr)

    N = N[mask2]
    SNR = SNR[mask2]
    inv_snr = inv_snr[mask2]

    # ============================================================
    # EMPIRICAL FIT: Nopt = alpha / SNR
    # ============================================================

    alpha = np.sum(inv_snr * N) / np.sum(inv_snr**2)

    N_fit = alpha * inv_snr

    ss_res = np.sum((N - N_fit)**2)
    ss_tot = np.sum((N - np.mean(N))**2)
    r2_emp = 1 - ss_res / ss_tot

    print("Empirical alpha:", alpha)
    print("Empirical R2:", r2_emp)

    # ============================================================
    # THEORY / CONCEPTUAL PREDICTION
    # N_theory = C(r) / SNR
    # C(r)=r²/(1-r²)
    # ============================================================

    C_theory = r_threshold**2 / (1 - r_threshold**2)

    N_theory = C_theory * inv_snr

    # relation N_bootstrap = beta * N_theory
    beta = np.sum(N_theory * N) / np.sum(N_theory**2)
    N_theory_scaled = beta * N_theory

    ss_res_th = np.sum((N - N_theory_scaled)**2)
    r2_th = 1 - ss_res_th / ss_tot

    print("Theory coefficient C(r):", C_theory)
    print("Theory scaling beta:", beta)
    print("Theory comparison R2:", r2_th)

    # ============================================================
    # BINNED MEANS
    # ============================================================

    def binned_mean(x, y, nbins=45):
        bins = np.linspace(np.nanpercentile(x, 1), np.nanpercentile(x, 99), nbins)
        digitized = np.digitize(x, bins)

        bx, by = [], []

        for i in range(1, len(bins)):
            vals = y[digitized == i]
            xs = x[digitized == i]

            if len(vals) > 10:
                bx.append(np.nanmean(xs))
                by.append(np.nanmean(vals))

        return np.array(bx), np.array(by)

    bin_x, bin_y = binned_mean(inv_snr, N)
    bin_th_x, bin_th_y = binned_mean(N_theory, N)

    # ============================================================
    # MAP COLOR SCALES
    # ============================================================

    nopt_vmin = max(1, np.nanpercentile(opt, 1))
    nopt_vmax = np.nanpercentile(opt, 99)

    snr_positive = snr.where(snr > 0)
    snr_vmin = np.nanpercentile(snr_positive, 1)
    snr_vmax = np.nanpercentile(snr_positive, 99)

    # ============================================================
    # FIGURE
    # ============================================================

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.titlesize": 13
    })

    fig = plt.figure(figsize=(8, 12.0))

    gs = gridspec.GridSpec(
        3, 2,
        height_ratios=[0.9, 1.0, 0.95],
        width_ratios=[1, 1],
        hspace=0.34,
        wspace=0.18
    )

    proj = ccrs.Robinson()
    trans = ccrs.PlateCarree()

    # ============================================================
    # PANEL A — RECOVERABILITY SPACE (FROM FIG_06)
    # ============================================================

    ax0 = fig.add_subplot(gs[0, :])

    thresholds = [1, 3, 5, 10, 30]
    threshold_colors = {
        th: plt.rcParams["axes.prop_cycle"].by_key()["color"][i]
        for i, th in enumerate(thresholds)
    }

    N_curve = np.logspace(0, 3, 600)  # 1 to 1000 members
    r_values = [0.18, 0.30, 0.40, 0.50, 0.70, 0.90]

    grey_levels = {
        0.18: "0.82", 0.30: "0.68", 0.40: "0.60",
        0.50: "0.48", 0.70: "0.30", 0.90: "0.00"
    }

    line_widths = {
        0.18: 1.6, 0.30: 1.8, 0.40: 2.0,
        0.50: 2.0, 0.70: 2.1, 0.90: 3.0
    }

    label_x_positions = {
        0.18: 2.0, 0.30: 4.0, 0.40: 8.0,
        0.50: 18.0, 0.70: 70.0, 0.90: 260.0
    }

    for r in r_values:
        inv_snr_curve = N_curve * (1 - r**2) / r**2

        ax0.plot(
            N_curve,
            inv_snr_curve,
            color=grey_levels[r],
            lw=line_widths[r],
        )

        label_x = label_x_positions[r]
        label_y = label_x * (1 - r**2) / r**2 - 12

        ax0.text(
            label_x,
            label_y * 1.13,
            rf"$r={r:.2f}$",
            color=grey_levels[r],
            fontsize=9,
            ha="center",
            va="bottom",
            clip_on=True,
            rotation=18,
        )

    # N = 1 single-realization line
    ax0.axvline(1, color="0.15", lw=1.2, ls="--", zorder=1)
    ax0.text(
        1.05, 650, "Single realization",
        fontsize=9, va="top", ha="left", color="0.15"
    )
    ax0.text(
        1.05, 450, "$N=1$",
        fontsize=9, va="top", ha="left", color="0.15"
    )

    # Threshold markers at N=1
    for th in thresholds:
        r_at_n1 = np.sqrt(1 / (1 + th))

        ax0.scatter(
            1,
            th,
            s=58,
            marker="o",
            color=threshold_colors[th],
            edgecolor="white",
            linewidth=0.7,
            zorder=6,
            clip_on=False,
        )

    # Example quantities retained from FIG_06
    N1 = 1
    inv_snr1 = 10
    r1 = np.sqrt(N1 / (N1 + inv_snr1))

    r_target = 0.70
    inv_snr_target = 10
    N_target = inv_snr_target * r_target**2 / (1 - r_target**2)

    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlim(0.85, 1000)
    ax0.set_ylim(0.5, 1000)
    ax0.set_xlabel("Available sampling (N)")
    ax0.set_ylabel(r"Inverse signal-to-noise ratio ($1/\mathrm{SNR}$)")
    ax0.set_title("a | Recoverability space", fontweight="bold")
    ax0.grid(True, which="both", alpha=0.18)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # ============================================================
    # LEVELS FOR MAPS
    # ============================================================

    nopt_levels = np.linspace(20, 500, 21)

    snr_levels = np.logspace(
        np.log10(0.002),
        np.log10(0.05),
        21
    )

    # ============================================================
    # PANEL B — NOPT MAP
    # ============================================================

    ax1 = plt.subplot(gs[1, 0], projection=proj)

    im1 = ax1.contourf(
        opt.lon,
        opt.lat,
        opt,
        levels=nopt_levels,
        cmap="CMRmap_r",
        extend="both",
        transform=trans
    )

    ax1.coastlines(linewidth=0.5)
    ax1.set_title("b | Required ensemble size", fontweight="bold")
    ax1.set_xticks([])
    ax1.set_yticks([])

    cb1 = plt.colorbar(
        im1,
        ax=ax1,
        orientation="horizontal",
        pad=0.05,
        fraction=0.045
    )
    cb1.set_ticks([20, 100, 200, 300, 400, 500])
    cb1.set_label(r"$N_{req}$ members")

    # ============================================================
    # PANEL C — SNR MAP
    # ============================================================

    from matplotlib.ticker import FixedLocator, FixedFormatter

    ax2 = plt.subplot(gs[1, 1], projection=proj)

    im2 = ax2.contourf(
        snr.lon,
        snr.lat,
        snr,
        levels=snr_levels,
        cmap="CMRmap",
        extend="both",
        transform=trans,
        norm=colors.LogNorm(vmin=0.002, vmax=0.05)
    )

    ax2.coastlines(linewidth=0.5)
    ax2.set_title("c | Signal-to-noise ratio", fontweight="bold")
    ax2.set_xticks([])
    ax2.set_yticks([])

    cb2 = plt.colorbar(
        im2,
        ax=ax2,
        orientation="horizontal",
        pad=0.05,
        fraction=0.045
    )

    ticks = [0.002, 0.005, 0.01, 0.02, 0.05]
    cb2.locator = FixedLocator(ticks)
    cb2.formatter = FixedFormatter(["0.002", "0.005", "0.01", "0.02", "0.05"])
    cb2.update_ticks()
    cb2.set_label(r"$SNR=\sigma_F^2/\sigma_I^2$  (log scale)")

    # ============================================================
    # PANEL D — EMPIRICAL SCALING
    # ============================================================

    ax3 = plt.subplot(gs[2, 0])

    ax3.scatter(
        inv_snr,
        N,
        s=2,
        alpha=0.04,
        color="0.35",
        rasterized=True
    )

    # ax3.plot(bin_x, bin_y, color="black", lw=2.8, label="Binned mean")

    xline = np.linspace(
        np.nanpercentile(inv_snr, 1),
        np.nanpercentile(inv_snr, 99),
        300
    )

    ax3.plot(
        xline,
        alpha * xline,
        color="black",
        ls="--",
        lw=2.2,
        label=rf"$N_{{req}}={alpha:.2f}/SNR$"
    )

    ax3.set_xlabel(r"$1/SNR$")
    ax3.set_ylabel(r"Bootstrap estimate of $N_{req}$")
    ax3.set_title("d | Emergent detectability law", fontweight="bold")

    ax3.text(
        0.05, 0.92,
        rf"$N_{{req}}=\alpha/SNR$" + "\n" +
        rf"$\alpha={alpha:.2f}$, $R^2={r2_emp:.2f}$",
        transform=ax3.transAxes,
        fontweight="bold",
        va="top"
    )

    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, loc="lower right")

    # ============================================================
    # PANEL E — THEORY / CONCEPTUAL COMPARISON
    # ============================================================

    ax4 = plt.subplot(gs[2, 1])

    ax4.scatter(
        N_theory,
        N,
        s=2,
        alpha=0.04,
        color="0.35",
        rasterized=True
    )

    # ax4.plot(bin_th_x, bin_th_y, color="black", lw=2.8, label="Binned mean")

    xth = np.linspace(
        np.nanpercentile(N_theory, 1),
        np.nanpercentile(N_theory, 99),
        300
    )

    ax4.plot(
        xth,
        beta * xth,
        color="black",
        ls="--",
        lw=2.2,
        label=rf"$N_{{req}}={beta:.2f}N_{{th}}$"
    )

    ax4.set_xlabel(r"Theoretical estimate of $N_{req}$ ($N_{th}$)")
    ax4.set_ylabel(r"Bootstrap estimate of $N_{req}$")
    ax4.set_title("e | Analytical prediction", fontweight="bold")

    ax4.text(
        0.05, 0.92,
        rf"$N_{{th}}=\frac{{r^2}}{{1-r^2}}  (\frac{{1}}{{SNR}})$" + "\n" +
        rf"$r={r_threshold}$ → $N_{{th}}$=${C_theory:.2f}$ $(\frac{{1}}{{SNR}})$" + "\n" +
        rf"$R^2={r2_th:.2f}$",
        transform=ax4.transAxes,
        fontweight="bold",
        va="top"
    )

    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.legend(frameon=False, loc="lower right")

    plt.tight_layout()

    plt.savefig(
        "Figure2.png",
        dpi=400,
        bbox_inches="tight"
    )
    plt.savefig(
        "Figure2.pdf",
        bbox_inches="tight"
    )

    plt.close("all")

def figure3():
    import os
    import glob
    import numpy as np
    import xarray as xr
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from cartopy.util import add_cyclic_point
    from scipy.stats import pearsonr

    # ============================================================
    # SETTINGS
    # ============================================================

    start_year = 1940
    end_year = 2014
    MIN_YEARS = 10
    N_single = 1
    NOPT_MAX = 1000

    variables = {
        "pr": {
            "model_files": "pr_Amon_*historical*.nc",
            "model_var": "pr",
            "obs_file": 'era5_pr_1940_2025Regrid2d.nc',
            "obs_var_candidates": ["tp", "pr", "precip", "pre"],
            "nopt_file": 'pr_Nreq_bootstrap_Percentile5_r0.7.nc',
            "label": "Precipitation"
        },
        "tas": {
            "model_files": 'TAS/tas_Amon_*historical*.nc',
            "model_var": "tas",
            "obs_file": 'ERA5_tas_yearly_2degGrid_1940_2025.nc',
            "obs_var_candidates": ["tas", "t2m", "2t"],
            "nopt_file": 'TAS/tas_Nreq_bootstrap_Percentile5_r0.95.nc',
            "label": "Temperature"
        },
        "psl": {
            "model_files": 'PSL/psl_Amon_*historical*.nc',
            "model_var": "psl",
            "obs_file": 'ERA5_slp_yearly_2degGrid_1940_2025.nc',
            "obs_var_candidates": ["slp", "msl", "psl"],
            "nopt_file": 'PSL/psl_Nreq_bootstrap_Percentile5_r0.7.nc',
            "label": "Sea level pressure"
        }
    }

    nopt_bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, np.inf]
    nopt_labels = [
        "0-10", "10-20", "20-30", "30-40", "40-50",
        "50-60", "60-70", "70-80", "80-90", "90-100", ">100"
    ]

    rth_bins = np.arange(0.0, 0.81, 0.1)
    rth_labels = [
        "0/0.1", "0.1/0.2", "0.2/0.3", "0.3/0.4", "0.4/0.5",
        "0.5/0.6", "0.6/0.7", "0.7/0.8"]

    # ============================================================
    # FUNCTIONS
    # ============================================================

    def find_var(ds, candidates):
        for v in candidates:
            if v in ds.data_vars:
                return v
        raise ValueError(f"No matching variable found. Available variables: {list(ds.data_vars)}")


    def standardize_names(da):
        rename = {}

        for old, new in [
            ("latitude", "lat"), ("nav_lat", "lat"), ("y", "lat"),
            ("longitude", "lon"), ("nav_lon", "lon"), ("x", "lon")
        ]:
            if old in da.dims or old in da.coords:
                rename[old] = new

        if rename:
            da = da.rename(rename)

        if "time" in da.dims:
            da = (
                da.assign_coords(year=da["time"].dt.year)
                .swap_dims({"time": "year"})
                .drop_vars("time", errors="ignore")
            )
        elif "year" not in da.dims:
            raise ValueError("No time or year dimension found")

        da = da.sel(year=slice(start_year, end_year))

        if "lon" not in da.coords or "lat" not in da.coords:
            raise ValueError(f"Missing lat/lon coords. Dims are {da.dims}, coords are {list(da.coords)}")

        lon = (((da.lon + 180) % 360) - 180)
        da = da.assign_coords(lon=lon).sortby("lon")
        da = da.sortby("lat")

        _, ilon = np.unique(np.asarray(da.lon), return_index=True)
        _, ilat = np.unique(np.asarray(da.lat), return_index=True)

        da = da.isel(lon=np.sort(ilon), lat=np.sort(ilat))

        return da.transpose("year", "lat", "lon").astype("float32")


    def standardize_spatial(da):
        rename = {}

        for old, new in [
            ("latitude", "lat"), ("nav_lat", "lat"), ("y", "lat"),
            ("longitude", "lon"), ("nav_lon", "lon"), ("x", "lon")
        ]:
            if old in da.dims or old in da.coords:
                rename[old] = new

        if rename:
            da = da.rename(rename)

        if "lon" not in da.coords or "lat" not in da.coords:
            raise ValueError(f"Missing lat/lon coords. Dims are {da.dims}, coords are {list(da.coords)}")

        lon = (((da.lon + 180) % 360) - 180)
        da = da.assign_coords(lon=lon).sortby("lon")
        da = da.sortby("lat")

        _, ilon = np.unique(np.asarray(da.lon), return_index=True)
        _, ilat = np.unique(np.asarray(da.lat), return_index=True)

        da = da.isel(lon=np.sort(ilon), lat=np.sort(ilat))

        return da.transpose("lat", "lon").astype("float32")


    def open_model_member(path, varname):
        with xr.open_dataset(path) as ds:
            da = standardize_names(ds[varname])
        return da.load()


    def open_obs(path, candidates, target_grid):
        with xr.open_dataset(path) as ds:
            obs_var = find_var(ds, candidates)
            print("Observation variable used:", obs_var)
            obs = standardize_names(ds[obs_var])

        obs = obs.interp(
            lat=target_grid.lat,
            lon=target_grid.lon,
            method="linear"
        )

        return obs.transpose("year", "lat", "lon")


    def open_nopt(path, target_grid):
        with xr.open_dataset(path) as ds:
            nopt = ds["optimal_members"]

        nopt = standardize_spatial(nopt)
        nopt = nopt.where(nopt <= NOPT_MAX)

        nopt = nopt.interp(
            lat=target_grid.lat,
            lon=target_grid.lon,
            method="nearest"
        )

        return nopt.transpose("lat", "lon")


    def pearson_r_p(x, y):
        mask = np.isfinite(x) & np.isfinite(y)

        if mask.sum() < MIN_YEARS:
            return np.nan, np.nan

        x = x[mask]
        y = y[mask]

        if np.nanstd(x) == 0 or np.nanstd(y) == 0:
            return np.nan, np.nan

        return pearsonr(x, y)


    def corr_pval(a, b):
        a, b = xr.align(a, b, join="inner")

        return xr.apply_ufunc(
            pearson_r_p,
            a,
            b,
            input_core_dims=[["year"], ["year"]],
            output_core_dims=[[], []],
            vectorize=True,
            output_dtypes=[float, float]
        )


    def load_members_safe(file_pattern, varname):
        files = sorted(glob.glob(file_pattern))

        if not files:
            raise FileNotFoundError(f"No files found for pattern: {file_pattern}")

        members = []
        template = None

        print(f"Found {len(files)} files for {varname}")

        for f in files:
            try:
                da = open_model_member(f, varname)

                if template is None:
                    template = da
                else:
                    same_grid = (
                        da.sizes == template.sizes
                        and np.allclose(da.lat.values, template.lat.values)
                        and np.allclose(da.lon.values, template.lon.values)
                        and np.array_equal(da.year.values, template.year.values)
                    )

                    if not same_grid:
                        da = da.interp(
                            year=template.year,
                            lat=template.lat,
                            lon=template.lon,
                            method="linear"
                        )
                        da = da.transpose("year", "lat", "lon")

                members.append(da.expand_dims(member=[len(members)]))

            except Exception as e:
                print("Skipping:", f, "--", e)

        if not members:
            raise ValueError(f"No valid files found for {varname}")

        ens = xr.concat(
            members,
            dim="member",
            coords="minimal",
            compat="override",
            join="override"
        )

        print(
            "Members used:",
            ens.sizes["member"],
            "grid:",
            ens.sizes["lat"],
            "x",
            ens.sizes["lon"]
        )

        return ens


    def compute_forced_snr_rth(file_pattern, varname, N=1):
        ens = load_members_safe(file_pattern, varname)

        forced = ens.mean("member", skipna=True)

        forced_anom = forced - forced.mean("year", skipna=True)
        signal_var = forced_anom.var("year", skipna=True)

        internal = ens - forced
        internal = internal - internal.mean("year", skipna=True)

        noise_var = internal.var("year", skipna=True).mean("member", skipna=True)

        snr = signal_var / noise_var
        snr = snr.where(np.isfinite(snr) & (snr > 0))

        rth = np.sqrt((N * snr) / (1.0 + N * snr))
        rth = rth.clip(min=0, max=1).where(np.isfinite(rth))

        return forced, rth


    def box_data_robs_by_nopt(robs, nopt, bins):
        robs, nopt = xr.align(robs, nopt, join="inner")

        r_obs = robs.values.ravel()
        n = nopt.values.ravel()

        mask = np.isfinite(r_obs) & np.isfinite(n) & (n > 0)

        r_obs = r_obs[mask]
        n = n[mask]

        data = []
        counts = []

        for i in range(len(bins) - 1):
            m = (n >= bins[i]) & (n < bins[i + 1])

            vals = r_obs[m]
            vals = vals[np.isfinite(vals)]

            counts.append(len(vals))
            data.append(vals if len(vals) > 5 else np.array([np.nan]))

        return data, counts


    def box_data_robs_by_rth(robs, rth, bins):
        robs, rth = xr.align(robs, rth, join="inner")

        r_obs = robs.values.ravel()
        r_theory = rth.values.ravel()

        mask = np.isfinite(r_obs) & np.isfinite(r_theory)

        r_obs = r_obs[mask]
        r_theory = r_theory[mask]

        data = []
        counts = []

        for i in range(len(bins) - 1):
            m = (r_theory >= bins[i]) & (r_theory < bins[i + 1])

            vals = r_obs[m]
            vals = vals[np.isfinite(vals)]

            counts.append(len(vals))
            data.append(vals if len(vals) > 5 else np.array([np.nan]))

        return data, counts


    def cyclic_for_plot(da):
        arr, lon = add_cyclic_point(
            da.values,
            coord=da.lon.values,
            axis=-1
        )

        return lon, da.lat.values, arr


    # ============================================================
    # COMPUTE
    # ============================================================

    corr_maps = {}
    pval_maps = {}
    rth_maps = {}

    box_data_nopt = {}
    box_data_rth = {}

    bin_counts_nopt = {}
    bin_counts_rth = {}

    for varname, info in variables.items():

        print("\n================================")
        print("Processing:", varname)
        print("================================")

        forced, rth = compute_forced_snr_rth(
            info["model_files"],
            info["model_var"],
            N=N_single
        )

        obs = open_obs(
            info["obs_file"],
            info["obs_var_candidates"],
            forced
        )

        forced_aligned, obs_aligned = xr.align(
            forced,
            obs,
            join="inner"
        )

        corr, pval = corr_pval(
            forced_aligned,
            obs_aligned
        )

        rth, corr, pval = xr.align(
            rth,
            corr,
            pval,
            join="inner"
        )

        nopt = open_nopt(
            info["nopt_file"],
            corr
        )

        nopt, corr_for_nopt = xr.align(
            nopt,
            corr,
            join="inner"
        )

        corr_maps[varname] = corr
        pval_maps[varname] = pval
        rth_maps[varname] = rth

        box_data_nopt[varname], bin_counts_nopt[varname] = box_data_robs_by_nopt(
            corr_for_nopt,
            nopt,
            nopt_bins
        )

        box_data_rth[varname], bin_counts_rth[varname] = box_data_robs_by_rth(
            corr,
            rth,
            rth_bins
        )

        print(
            "corr min/median/max:",
            float(corr.min()),
            float(corr.median()),
            float(corr.max())
        )

        print(
            "Nopt bin counts:",
            dict(zip(nopt_labels, bin_counts_nopt[varname]))
        )

        print(
            "rth bin counts:",
            dict(zip(rth_labels, bin_counts_rth[varname]))
        )


    # ============================================================
    # FIGURE
    # ============================================================

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9
    })

    fig = plt.figure(figsize=(17, 10), constrained_layout=False)

    gs = fig.add_gridspec(
        4,
        3,
        height_ratios=[1, 1, 1, 0.10],
        width_ratios=[1.15, 1.0, 1.0],
        hspace=0.28,
        wspace=0.24
    )

    proj = ccrs.Robinson()
    trans = ccrs.PlateCarree()

    vmin = -0.8
    vmax = 0.8

    letters = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]
    var_order = ["pr", "tas", "psl"]

    im_corr = None

    for i, varname in enumerate(var_order):

        info = variables[varname]
        label = info["label"]

        corr = corr_maps[varname]
        pval = pval_maps[varname]
        rth = rth_maps[varname]

        # ========================================================
        # COLUMN 1 : ERA5-FORCED CORRELATION MAP
        # from Nopt inverse script
        # ========================================================

        ax_map = fig.add_subplot(
            gs[i, 0],
            projection=proj
        )

        lon_plot, lat_plot, corr_plot = cyclic_for_plot(corr)

        im_corr = ax_map.pcolormesh(
            lon_plot,
            lat_plot,
            corr_plot,
            cmap="RdBu_r",
            vmin=vmin,
            vmax=vmax,
            shading="auto",
            transform=trans,
            rasterized=True
        )

        not_sig = pval > 0.05
        lon_sig, lat_sig, sig_plot = cyclic_for_plot(not_sig)

        ax_map.contourf(
            lon_sig,
            lat_sig,
            sig_plot,
            levels=[0.5, 1],
            colors="none",
            hatches=["///"],
            transform=trans
        )

        ax_map.coastlines(linewidth=0.5)
        ax_map.set_global()

        ax_map.set_title(
            f"{letters[3*i]} | {label}",
            fontweight="bold"
        )

        ax_map.set_xticks([])
        ax_map.set_yticks([])

        # ========================================================
        # COLUMN 2 : CORRELATION VS NOPT
        # from Nopt inverse script
        # ========================================================

        ax_box_nopt = fig.add_subplot(gs[i, 1])

        bp = ax_box_nopt.boxplot(
            box_data_nopt[varname],
            patch_artist=True,
            showfliers=False,
            widths=0.55
        )

        for patch in bp["boxes"]:
            patch.set_facecolor("0.75")
            patch.set_edgecolor("black")

        for key in ["whiskers", "caps"]:
            for item in bp[key]:
                item.set_color("black")

        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(2)

        ax_box_nopt.axhline(
            y=0,
            color="0.35",
            lw=1.0,
            ls="--"
        )
        ax_box_nopt.set_ylim(-1, 1)
        ax_box_nopt.set_ylabel("Observed-forced correlation")

        ax_box_nopt.set_title(
            rf"{letters[3*i+1]} | {label}",
            fontweight="bold"
        )

        ax_box_nopt.set_xticks(
            np.arange(1, len(nopt_labels) + 1)
        )

        ax_box_nopt.set_xticklabels(
            nopt_labels,
            rotation=35,
            ha="right"
        )

        if i == 2:
            ax_box_nopt.set_xlabel(r"$N_{req}$ bin")
        else:
            ax_box_nopt.tick_params(axis="x", which="both", labelbottom=False)

        ax_box_nopt.spines["top"].set_visible(False)
        ax_box_nopt.spines["right"].set_visible(False)

        # ========================================================
        # COLUMN 3 : CORRELATION VS RTH
        # from theoretical recoverability script
        # ========================================================

        ax_box_rth = fig.add_subplot(gs[i, 2])

        bp = ax_box_rth.boxplot(
            box_data_rth[varname],
            patch_artist=True,
            showfliers=False,
            widths=0.55
        )

        for patch in bp["boxes"]:
            patch.set_facecolor("0.75")
            patch.set_edgecolor("black")

        for key in ["whiskers", "caps"]:
            for item in bp[key]:
                item.set_color("black")

        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(2)

        ax_box_rth.axhline(
            0,
            color="0.35",
            lw=1.0,
            ls="--"
        )

        ax_box_rth.set_ylim(-1, 1)
        #ax_box_rth.set_ylabel("Observed-forced correlation")

        ax_box_rth.set_title(
            rf"{letters[3*i+2]} | {label}",
            fontweight="bold"
        )

        ax_box_rth.set_xticks(
            np.arange(1, len(rth_labels) + 1)
        )

        ax_box_rth.set_xticklabels(
            rth_labels,
            rotation=35,
            ha="right"
        )

        if i == 2:
            ax_box_rth.set_xlabel(
                rf"Theoretical recoverability bin, $r_{{th}}(N=1)$"
            )
        else:
            ax_box_rth.tick_params(axis="x", which="both", labelbottom=False)

        ax_box_rth.spines["top"].set_visible(False)
        ax_box_rth.spines["right"].set_visible(False)


    # ============================================================
    # COLORBAR
    # ============================================================

    cax = fig.add_subplot(gs[3, 0])

    cbar = fig.colorbar(
        im_corr,
        cax=cax,
        orientation="horizontal",
        extend="both"
    )

    cbar.set_label("Observed-forced correlation")

    fig.add_subplot(gs[3, 1]).axis("off")
    fig.add_subplot(gs[3, 2]).axis("off")


    # ============================================================
    # SAVE
    # ============================================================

    plt.savefig("Figure3.png",  dpi=400,    bbox_inches="tight")

    plt.savefig(    "Figure3.pdf",    bbox_inches="tight")

    plt.close("all")

def figure4():
    import xarray as xr
    import numpy as np
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm

    var="PR" #"PR" "TAS" "PSL"
    variable={"TAS":"temperature","PR":"precipitation","PSL":"SLP"}

    tod_file = f"{var}_ToD_expanding_invSNR_thresholds.nc"
    pop_file = "population_histsoc_ssp2_biascorrected_1850_2100_2deg_annual.nc"

    threshold_main = 10
    thresholds = [1, 3, 5, 10, 30]#, 50, 75, 100]

    output_png = "Figure4.png"
    output_pdf = "Figure4.pdf"

    ds_tod = xr.open_dataset(tod_file, decode_times=False)
    ds_pop = xr.open_dataset(pop_file, decode_times=False)

    pop = ds_pop["total_population"]

    if "time" in pop.dims:
        pop = pop.rename({"time": "end_year"})

    pop = pop.assign_coords(end_year=pop.end_year.astype(int))

    # Use the same longitude convention.
    if float(pop.lon.max()) > 180 and float(ds_tod.lon.min()) < 0:
        pop = pop.assign_coords(lon=((pop.lon + 180) % 360) - 180).sortby("lon")

    # Check grid dimensions.
    print("ToD grid:", ds_tod.sizes["lat"], ds_tod.sizes["lon"])
    print("Pop grid:", pop.sizes["lat"], pop.sizes["lon"])

    if ds_tod.sizes["lat"] != pop.sizes["lat"] or ds_tod.sizes["lon"] != pop.sizes["lon"]:
        raise ValueError("Population and detectability grid dimensions differ.")

    # Align population coordinates with the detectability grid.
    # Only after checking grid dimensions.
    pop = pop.assign_coords(lat=ds_tod.lat, lon=ds_tod.lon)

    years = ds_tod.end_year.values.astype(int)
    pop = pop.sel(end_year=years)

    population_fraction = {}

    for th in thresholds:
        tod_year = ds_tod[f"first_end_year_invSNR_lt_{th}"]

        frac_values = []

        for y in years:
            pop_y = pop.sel(end_year=y)

            # Cells that have reached the threshold by year y.
            mask = np.isfinite(tod_year) & (tod_year <= y)

            numerator = pop_y.where(mask).sum(("lat", "lon"), skipna=True)
            denominator = pop_y.sum(("lat", "lon"), skipna=True)

            frac = 100.0 * numerator / denominator
            frac_values.append(float(frac.values))

        population_fraction[th] = xr.DataArray(
            frac_values,
            coords={"end_year": years},
            dims=["end_year"],
            name=f"global_population_fraction_invSNR_lt_{th}",
        )

        print(th, population_fraction[th].values[0], population_fraction[th].values[-1])

    # Figure
    fig = plt.figure(figsize=(9, 13))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.0, 1.0], hspace=0.32)

    proj = ccrs.Robinson()
    trans = ccrs.PlateCarree()

    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    first_main = ds_tod[f"first_end_year_invSNR_lt_{threshold_main}"]

    bounds = [  1920, 2000, 2020, 2025, 2030, 2040, 2045, 2050, 2055, 2060, 2065, 2070, 2075, 2080, 2085, 2090, 2101]

    cmap = plt.get_cmap("RdYlBu_r", len(bounds) - 1).copy()
    norm = BoundaryNorm(bounds, cmap.N, clip=True)
    cmap.set_bad("lightgray")

    im = ax1.pcolormesh(
        first_main.lon,
        first_main.lat,
        first_main,
        cmap=cmap,
        norm=norm,
        transform=trans,
    )

    ax1.coastlines(linewidth=0.5)
    ax1.set_title(f"a | Time of Detectability (ToD) of forced {variable[var]} changes", fontweight="bold")
    ax1.set_xticks([])
    ax1.set_yticks([])

    cb = plt.colorbar(
        im, ax=ax1, orientation="horizontal", pad=0.05,
        fraction=0.045, spacing="uniform", ticks=bounds
    )
    cb.set_ticklabels([str(y) for y in bounds[:-1]] + ["2100"])
    cb.ax.tick_params(labelsize=8, labelrotation=45)
    #cb.set_label("ToD ($N_{opt}$ "+rf"< ${threshold_main}$)")
    cb.set_label(rf"ToD $\left(\frac{{1}}{{\mathrm{{SNR}}}} < {threshold_main}\right)$")

    ax2 = fig.add_subplot(gs[1, 0])
    for th in thresholds:
        ax2.plot(
            ds_tod.end_year,
            ds_tod[f"global_area_fraction_invSNR_lt_{th}"],
            lw=2,
            #label="$N_{opt}$"+rf"$ < {th}$",
            label=rf"$\frac{{1}}{{\mathrm{{SNR}}}} < {th}$",
        )

    ax2.set_title("b | Fraction of global area exceeding detectability thresholds", fontweight="bold")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Global area fraction (%)")
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.25)
    ax2.legend(frameon=False, ncol=3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax3 = fig.add_subplot(gs[2, 0])
    for th in thresholds:
        ax3.plot(
            population_fraction[th].end_year,
            population_fraction[th],
            lw=2,
            #label="$N_{opt}$"+rf"$ < {th}$",
            label=rf"$\frac{{1}}{{\mathrm{{SNR}}}} < {th}$",
        )

    target_year = 2100

    print("\nGlobal population fraction in 2100")
    print("--------------------------------------")
    print(f"{'1/SNR threshold':>12} | {'Population (%)':>16}")
    print("-" * 32)

    for th in thresholds:
        value_2100 = population_fraction[th].sel(
            end_year=target_year,
            method="nearest"
        ).item()

        actual_year = population_fraction[th].sel(
            end_year=target_year,
            method="nearest"
        ).end_year.item()

        print(f"{th:>12} | {value_2100:>16.2f}   year used: {actual_year}")

    ax3.set_title(
        f"c | Fraction of global population living in detectable {variable[var]}-change regions",
        fontweight="bold",
    )
    ax3.set_xlabel("Year")
    ax3.set_ylabel("Global population fraction (%)")
    ax3.set_ylim(0, 100)
    ax3.grid(True, alpha=0.25)
    ax3.legend(frameon=False, ncol=3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.savefig(output_png, dpi=400, bbox_inches="tight")
    plt.savefig(output_pdf, bbox_inches="tight")
    #plt.close(fig)
    plt.close("all")
    print("Saved:", output_png)
    print("Saved:", output_pdf)

def figure5():
    """Reviewer 1.6 et 2.3: DAMIP precipitation recoverability, streaming computation.

    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    python FIG_05_DAMIP_complete.py \
        --boot 1000 \
        --chunk 64 \
        --batch 20 \
        --output-dir figure5_final


    plot only
    ----
    python FIG_05_DAMIP_complete.py \
        --plot-only \
        --output-dir figure5_final


    """
    import argparse
    from pathlib import Path
    from collections import Counter
    import json
    import numpy as np
    import xarray as xr

    FORCINGS = ["ALL", "GHG", "AER", "NAT"]
    LISTS = dict(zip(FORCINGS, ["hist_sims", "ghglist", "aerlist", "natlist"]))
    EXPERIMENTS = dict(zip(FORCINGS, ["historical", "hist-GHG", "hist-aer", "hist-nat"]))
    START, END, RC = 1940, 2014, 0.7

    def inventory(directory, all_models):
        files = {}
        for f in FORCINGS:
            paths = [Path(s.strip()) for s in (directory / LISTS[f]).read_text().splitlines()
                     if s.strip() and not s.lstrip().startswith("#")]
            keys = set()
            for p in paths:
                tokens = p.name.split("_")
                if len(tokens) < 6 or tokens[:2] != ["pr", "Amon"] or tokens[3] != EXPERIMENTS[f]:
                    raise ValueError(f"Unexpected filename: {p}")
                key = tuple(tokens[2:5])
                if key in keys:
                    raise ValueError(f"Duplicate model/member: {p}")
                keys.add(key)
            files[f] = paths
        common = set.intersection(*(set(p.name.split("_")[2] for p in v) for v in files.values()))
        if not all_models and not common:
            raise ValueError("No common models")
        for f in FORCINGS:
            if not all_models:
                files[f] = [p for p in files[f] if p.name.split("_")[2] in common]
            print(f, len(files[f]), Counter(p.name.split("_")[2] for p in files[f]))
            if len(files[f]) < 2:
                raise ValueError(f"Too few members: {f}")
        print("Common models:", sorted(common))
        return files

    def read_member(path):
        with xr.open_dataset(path) as ds:
            da = ds["pr"]
            if "time" in da.dims:
                da = da.assign_coords(year=("time", da.time.dt.year.values)).swap_dims({"time":"year"})
            da = da.sortby("year").sel(year=slice(START, END))
            da = da.sortby("lat").sortby("lon").transpose("year","lat","lon")
            if not np.array_equal(da.year.values, np.arange(START, END+1)):
                raise ValueError(f"Missing/duplicate years: {path}")
            x = da.values.astype(np.float64)
            lat, lon = da.lat.values.copy(), da.lon.values.copy()
        if not np.isfinite(x).any(axis=(1,2)).all():
            raise ValueError(f"Empty year: {path}")
        return x, lat, lon

    def compute(paths, grid):
        mean = m2 = complete = None
        for m, path in enumerate(paths, 1):
            x, lat, lon = read_member(path)
            if grid is None:
                grid = (lat, lon)
            if not all(np.array_equal(a,b) for a,b in zip(grid,(lat,lon))):
                raise ValueError(f"Grid mismatch: {path}")
            valid = np.isfinite(x).all(axis=0)
            x[:, ~valid] = 0
            x -= x.mean(axis=0)
            if mean is None:
                mean = np.zeros_like(x)
                m2 = np.zeros(x.shape[1:])
                complete = valid.copy()
            complete &= valid
            delta = x - mean
            mean += delta/m
            m2 += np.einsum("ijk,ijk->jk", delta, x-mean)/x.shape[0]
            if m % 25 == 0 or m == len(paths):
                print(f"  {m}/{len(paths)}", flush=True)
        noise = m2/(m-1)
        raw = np.mean(mean**2, axis=0)
        corrected = raw-noise/m
        valid = complete & np.isfinite(corrected) & np.isfinite(noise) & (noise>0)
        snr = np.full_like(noise,np.nan)
        snr_raw = snr.copy()
        snr[valid] = np.maximum(corrected[valid]/noise[valid],0)
        snr_raw[valid] = raw[valid]/noise[valid]
        nth = np.full_like(snr,np.nan)
        nth[valid & (snr==0)] = np.inf
        pos = valid & (snr>0)
        nth[pos] = RC**2/(1-RC**2)/snr[pos]
        data = dict(snr=snr,snr_raw=snr_raw,nth=nth,
                    signal_corrected=np.where(valid,corrected,np.nan),
                    residual_variance=np.where(valid,noise,np.nan))
        return xr.Dataset({k:(("lat","lon"),v) for k,v in data.items()},
                          coords=dict(lat=lat,lon=lon)).assign(members=m), grid

    def plot(ds, prefix, nmax):
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm, ListedColormap, BoundaryNorm
        from matplotlib.patches import Patch
        import cartopy.crs as ccrs
        from cartopy.util import add_cyclic_point
        N = ds.nth.sel(forcing=FORCINGS).values
        common = ~np.isnan(N).any(axis=0)
        if not common.any():
            raise ValueError("No common valid cells")
        w = np.broadcast_to(np.cos(np.deg2rad(ds.lat.values))[:,None],common.shape)
        def pct(mask, domain=common):
            return float(100*w[mask & domain].sum()/w[domain].sum()) if w[domain].sum()>0 else np.nan
        stats = {"common_global_area_pct":pct(common,np.ones_like(common))}
        finite = N[np.isfinite(N)&(N>0)]
        lo = 10**np.floor(np.log10(min(1.,finite.min()))) if finite.size else 1.
        overflow = nmax*1.6

        plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                             "font.size":8,"axes.titlesize":9,"axes.labelsize":9,
                             "axes.linewidth":0.65,"pdf.fonttype":42,"ps.fonttype":42})
        fig = plt.figure(figsize=(10.8,6.6))
        # Dedicated axes for colorbars: never resize an individual panel.
        gs = fig.add_gridspec(2, 4, width_ratios=[1,1,1,.045],
                              height_ratios=[1, .60], left=.075,right=.93,
                              bottom=.19,top=.93,wspace=.32,hspace=.48)
        hbs=[]
        topaxes=[]
        for j,f in enumerate(FORCINGS[1:]):
            ax = fig.add_subplot(gs[0,j])
            topaxes.append(ax)
            ax.set_box_aspect(1)
            x,y = N[0],N[j+1]
            both = common & np.isfinite(x)&np.isfinite(y)
            inside = both & (x<=nmax)&(y<=nmax)
            if inside.any():
                hb = ax.hexbin(x[inside],y[inside],gridsize=40,xscale="log",yscale="log",
                               extent=(np.log10(lo),np.log10(nmax),np.log10(lo),np.log10(nmax)),
                               mincnt=1,cmap="viridis",norm=LogNorm(vmin=1),rasterized=True)
                hbs.append(hb)
            for mask,color,marker,label in [(both & ~inside,"grey",".",f"Finite > {nmax:g}"),
                    (common & (np.isinf(x)|np.isinf(y)),"firebrick","x","Unresolved")]:
                ax.scatter(np.where(x[mask]>nmax,overflow,x[mask]),
                           np.where(y[mask]>nmax,overflow,y[mask]),
                           s=8,c=color,marker=marker,alpha=.3,label=label,rasterized=True)
            ax.plot([lo,nmax],[lo,nmax],"k--",lw=1)
            ax.axvline(nmax,color="grey",lw=.5)
            ax.axhline(nmax,color="grey",lw=.5)
            ax.set(xscale="log",yscale="log",xlim=(lo*.9,overflow*1.3),
                   ylim=(lo*.9,overflow*1.3),xlabel=r"$N_{\rm th}$ (ALL)",
                   ylabel=rf"$N_{{\rm th}}$ ({f})")
            ax.set_title(f"{'abc'[j]} | ALL vs. {f}",loc="left",fontweight="bold")
            ratio=y[both]/x[both]
            ww=w[both]
            order=np.argsort(ratio)
            med=float(ratio[order][np.searchsorted(np.cumsum(ww[order]),ww.sum()/2)]) if ratio.size else None
            stats[f]=dict(single_lower_finite_pairs_pct=pct(y<x,both),
                          finite_pairs_pct=pct(both),single_unresolved_pct=pct(np.isinf(y)),
                          all_unresolved_pct=pct(np.isinf(x)),median_finite_ratio=med)
            ax.text(.03,.97,f"Single < ALL: {pct(y<x,both):.0f}% (finite pairs)\n"
                    f"Finite pairs: {pct(both):.0f}%\nSingle unresolved: {pct(np.isinf(y)):.0f}%",
                    transform=ax.transAxes,va="top",fontsize=7,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.9))


        if hbs:
            vmax=max(float(h.get_array().max()) for h in hbs)
            norm=LogNorm(vmin=1,vmax=max(2,vmax))
            for h in hbs: h.set_norm(norm)
            cax=fig.add_subplot(gs[0,3])
            fig.colorbar(hbs[0],cax=cax,label="Grid-cell count")
        from matplotlib.lines import Line2D
        fig.legend(handles=[
            Line2D([],[],marker=".",linestyle="none",color="grey",label=f"Finite > {nmax:g}"),
            Line2D([],[],marker="x",linestyle="none",color="firebrick",label="Unresolved")],
            loc="center",bbox_to_anchor=(.50,.465),ncol=2,frameon=False,fontsize=8)
        single=np.where(np.isnan(N[1:]),np.inf,N[1:])
        minimum=single.min(axis=0)
        ties=np.isclose(single,minimum[None],rtol=1e-10,atol=0).sum(axis=0)>1
        winner=np.where(np.isfinite(minimum)&~ties,single.argmin(axis=0)+1,0).astype(float)
        winner[~common]=np.nan

        colors=["#D0D0D0","#D55E00","#0072B2","#009E73"]
        labels=["Unresolved / tied","GHG","AER","NAT"]
        cmap=ListedColormap(colors)
        cmap.set_bad((0,0,0,0))
        stats["winner_area_pct"]={l:pct(winner==k) for k,l in enumerate(labels)}
        # Sort longitude and latitude, use explicit cell edges and masked float
        # arrays. Avoid Cartopy's categorical pcolormesh wrap artefact.
        lon=np.asarray(ds.lon.values,dtype=float)
        lat=np.asarray(ds.lat.values,dtype=float)
        lon=(lon+180)%360-180
        ix=np.argsort(lon); iy=np.argsort(lat)
        lon=lon[ix]; lat=lat[iy]
        keep=np.r_[True,np.diff(lon)>1e-8]
        ix=ix[keep]; lon=lon[keep]
        def edges(v):
            return np.r_[v[0]-(v[1]-v[0])/2,(v[:-1]+v[1:])/2,
                         v[-1]+(v[-1]-v[-2])/2]
        xe=edges(lon); ye=np.clip(edges(lat),-90,90)
        # Continuous normalization with discrete colors avoids integer norm wrapping issues.
        maps=[]
        for col,z,title in [
            (0,winner,"d  | Most recoverable forcing"),
            (1,ds.correlation_winner.values,"e  | Strongest correspondence with ALL"),
            (2,ds.stability.values,"f  | Classification stability")]:
            ax=fig.add_subplot(gs[1,col],projection=ccrs.Robinson())
            ax.set_global()
            zz=np.asarray(z,dtype=float)[np.ix_(iy,ix)]
            zz=np.ma.masked_invalid(zz)
            if col<2:
                im=ax.pcolormesh(xe,ye,zz,cmap=cmap,
                    vmin=-.5,vmax=3.5,shading="flat",
                    transform=ccrs.PlateCarree(),rasterized=True)
            else:
                im=ax.pcolormesh(xe,ye,zz,cmap="viridis",vmin=0,vmax=1,
                    shading="flat",transform=ccrs.PlateCarree(),rasterized=True)
            ax.coastlines(linewidth=.45)
            ax.set_title(title,loc="left",fontweight="bold",pad=7)
            maps.append(ax)
        fig.canvas.draw()
        # Align legends and horizontal colorbar in a separate bottom strip.
        p0,p1,p2=[ax.get_position() for ax in maps]
        fig.legend(handles=[Patch(facecolor=c,edgecolor="none",label=l)
                    for c,l in zip(colors,["Unclassified","GHG","AER","NAT"])],
                    loc="center",bbox_to_anchor=((p0.x0+p1.x1)/2,.115),
                    ncol=4,frameon=False,fontsize=8,columnspacing=1.1,handlelength=1.3)
        cax=fig.add_axes([p2.x0+.025,.115,p2.width-.05,.018])
        fig.colorbar(im,cax=cax,orientation="horizontal",ticks=np.linspace(0,1,6),
                     label="Frequency of baseline classification")
        print(json.dumps(stats,indent=2))
        Path(str(prefix)+"_stats.json").write_text(json.dumps(stats,indent=2))
        for ext in ["png","pdf"]:
            fig.savefig(str(prefix)+"."+ext,dpi=600,bbox_inches="tight")
        plt.close(fig)


    def corr(a,b):
        num=np.sum(a*b,axis=-2)
        den=np.sqrt(np.sum(a*a,axis=-2)*np.sum(b*b,axis=-2))
        return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)

    def classify(r):
        # No nominal Pearson p-value: serial dependence makes it unreliable.
        z=np.where(np.isfinite(r)&(r>0),r,-np.inf)
        mx=z.max(axis=0)
        ties=(z==mx[None]).sum(axis=0)>1
        return np.where(np.isfinite(mx)&~ties,z.argmax(axis=0)+1,0)

    def sensitivity(files, ds, args):
        import tempfile
        models=sorted(set(x.name.split("_")[2] for x in files["ALL"]))
        shape=(len(ds.lat),len(ds.lon)); cells=np.prod(shape); T=END-START+1
        common=~np.isnan(ds.nth.values).any(axis=0).ravel()
        ids=np.flatnonzero(common)
        rng=np.random.default_rng(args.seed)
        groups={f:{m:[x for x in files[f] if x.name.split("_")[2]==m] for m in models} for f in FORCINGS}
        # Disk-backed arrays: only spatial blocks are loaded for bootstrap.
        with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
            arrays={}
            plans={}
            for f in FORCINGS:
                for k,m in enumerate(models):
                    paths=groups[f][m]; n=len(paths)
                    a=np.lib.format.open_memmap(Path(tmp)/f"{f}_{k}.npy",mode="w+",dtype="float32",shape=(n,T,len(ids)))
                    for j,path in enumerate(paths):
                        x,lat,lon=read_member(path)
                        x=x.reshape(T,-1)[:,ids]; x-=x.mean(axis=0)
                        a[j]=x
                    a.flush(); arrays[f,m]=a
                    plans[f,m]=rng.multinomial(n,np.full(n,1/n),size=args.boot).astype("float32")/n
            K=len(models)
            outputs={key:np.full((3,cells),np.nan,dtype="float32") for key in ["correlation_member","correlation_model","correlation_loo_min","correlation_loo_max","winner_frequency"]}
            for key in ["correlation_winner","stability","model_weighted_winner","loo_agreement","model_weighting_agreement"]:
                outputs[key]=np.full(cells,np.nan,dtype="float32")
            for start in range(0,len(ids),args.chunk):
                sl=slice(start,min(start+args.chunk,len(ids))); ii=ids[sl]; C=len(ii)
                means={f:np.stack([arrays[f,m][:,:,sl].mean(axis=0) for m in models]) for f in FORCINGS}
                counts={f:np.array([len(groups[f][m]) for m in models]) for f in FORCINGS}
                member={f:np.average(means[f],axis=0,weights=counts[f]) for f in FORCINGS}
                equal={f:means[f].mean(axis=0) for f in FORCINGS}
                r=np.stack([corr(member["ALL"],member[f]) for f in FORCINGS[1:]])
                re=np.stack([corr(equal["ALL"],equal[f]) for f in FORCINGS[1:]])
                win=classify(r); we=classify(re)
                loo=[]
                for k in range(K):
                    reduced={f:(means[f].sum(axis=0)-means[f][k])/(K-1) for f in FORCINGS}
                    loo.append(np.stack([corr(reduced["ALL"],reduced[f]) for f in FORCINGS[1:]]))
                loo=np.stack(loo)
                hits=np.zeros(C); freq=np.zeros((3,C))
                # Bootstrap retains original model counts and member weights.
                for b in range(0,args.boot,args.batch):
                    bs=slice(b,min(b+args.batch,args.boot)); nb=bs.stop-bs.start
                    boot={}
                    for f in FORCINGS:
                        z=np.zeros((nb,T,C),dtype="float32")
                        for m,n in zip(models,counts[f]):
                            x=np.asarray(arrays[f,m][:,:,sl]).reshape(n,T*C)
                            z+=(plans[f,m][bs]@x).reshape(nb,T,C)*(n/counts[f].sum())
                        boot[f]=z
                    rb=np.stack([corr(boot["ALL"],boot[f]) for f in FORCINGS[1:]])
                    wb=classify(rb)
                    hits+=(wb==win[None]).sum(axis=0)
                    for k in range(3): freq[k]+=(wb==k+1).sum(axis=0)
                for key,val in [("correlation_member",r),("correlation_model",re),("correlation_loo_min",np.nanmin(loo,axis=0)),("correlation_loo_max",np.nanmax(loo,axis=0)),("winner_frequency",freq/args.boot)]:
                    outputs[key][:,ii]=val
                for key,val in [("correlation_winner",win),("model_weighted_winner",we),("stability",np.where(win>0,hits/args.boot,np.nan)),("loo_agreement",(np.stack([classify(z) for z in loo])==we[None]).mean(axis=0)),("model_weighting_agreement",win==we)]:
                    outputs[key][ii]=val
                print(f"Bootstrap spatial cells {sl.stop}/{len(ids)}",flush=True)
            ds=ds.assign_coords(single=FORCINGS[1:])
            for key,val in outputs.items():
                ds[key]=(("single","lat","lon"),val.reshape((3,)+shape)) if val.ndim==2 else (("lat","lon"),val.reshape(shape))
        ds.attrs.update(bootstrap_repetitions=args.boot,bootstrap_seed=args.seed,classification="largest positive temporal Pearson correlation; no significance test",bootstrap_limitation="singleton model members fixed; conditional on available models; independent resampling across experiments")
        return ds

    def main():
        p=argparse.ArgumentParser(description="Figure 5 DAMIP: six panels and composition sensitivity")
        p.add_argument("--list-dir",type=Path,default=Path("."))
        p.add_argument("--data-dir",type=Path,default=Path("."))
        p.add_argument("--output-dir",type=Path,default=Path("figure5_damip"))
        p.add_argument("--scratch",default=None)
        p.add_argument("--boot",type=int,default=1000)
        p.add_argument("--chunk",type=int,default=64)
        p.add_argument("--batch",type=int,default=20)
        p.add_argument("--seed",type=int,default=42)
        p.add_argument("--nmax",type=float,default=1000)
        p.add_argument("--inventory-only",action="store_true")
        p.add_argument("--plot-only",action="store_true")
        a=p.parse_args()
        if min(a.boot,a.chunk,a.batch)<1 or a.nmax<=1: p.error("Invalid numeric argument")
        a.output_dir.mkdir(parents=True,exist_ok=True)
        prefix=a.output_dir/"Figure5_DAMIP"; cache=prefix.with_suffix(".nc")
        if a.plot_only:
            with xr.open_dataset(cache) as d: ds=d.load()
        else:
            files=inventory(a.list_dir,False)
            if a.inventory_only:return
            files={f:[x if x.is_absolute() else a.data_dir/x for x in v] for f,v in files.items()}
            grid=None; results=[]
            for f in FORCINGS:
                print("Computing",f,flush=True)
                d,grid=compute(files[f],grid); results.append(d.expand_dims(forcing=[f]))
            ds=xr.concat(results,dim="forcing")
            ds.attrs.update(period=f"{START}-{END}",correlation_threshold=RC,weighting="member weighted",finite_reference_correction="pooled residual variance/M; approximate with structural heterogeneity")
            ds=sensitivity(files,ds,a)
            ds.to_netcdf(cache)
        plot(ds,prefix,a.nmax)
        # Area-weighted summary of sensitivity maps.
        w=np.broadcast_to(np.cos(np.deg2rad(ds.lat.values))[:,None],ds.stability.shape)
        def avg(z):
            ok=np.isfinite(z)
            return float(np.average(z[ok],weights=w[ok])) if ok.any() else None
        summary={k:avg(ds[k].values) for k in ["stability","loo_agreement","model_weighting_agreement"]}
        (a.output_dir/"sensitivity_summary.json").write_text(json.dumps(summary,indent=2))
        print(summary)


    main()

def figure6(run_main=True):
    """Independent within-SMILE recoverability validation, 1940–2014.

    python reviewer2_smile_crossfit_C1.py \
        --grouping family \
        --min-members 40 \
        --sizes 1 2 5 10 15 20 \
        --out reviewer2_smile_C1

    """
    import argparse, re
    from pathlib import Path
    import numpy as np
    import xarray as xr
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    def standardize_names(da, start_year, end_year):
        """Return a DataArray with dimensions year, lat, lon."""
        rename = {}
        for old, new in [
            ("latitude", "lat"), ("nav_lat", "lat"), ("y", "lat"),
            ("longitude", "lon"), ("nav_lon", "lon"), ("x", "lon"),
        ]:
            if old in da.dims or old in da.coords:
                rename[old] = new
        if rename:
            da = da.rename(rename)

        if "time" in da.dims:
            years = da["time"].dt.year
            da = da.assign_coords(year=("time", years.data)).swap_dims({"time": "year"})
            da = da.drop_vars("time", errors="ignore")
        elif "year" not in da.dims:
            raise ValueError("No time or year dimension found")

        da = da.sortby("year").sel(year=slice(start_year, end_year))
        if da.sizes.get("year", 0) == 0:
            raise ValueError(f"No data found between {start_year} and {end_year}")

        if "lon" not in da.coords or "lat" not in da.coords:
            raise ValueError(f"Missing lat/lon coordinates. Dims={da.dims}, coords={list(da.coords)}")

        lon = ((da.lon + 180) % 360) - 180
        da = da.assign_coords(lon=lon).sortby("lon").sortby("lat")

        _, ilon = np.unique(np.asarray(da.lon), return_index=True)
        _, ilat = np.unique(np.asarray(da.lat), return_index=True)
        da = da.isel(lon=np.sort(ilon), lat=np.sort(ilat))

        return da.transpose("year", "lat", "lon").astype("float32")


    def open_model_member(path, varname, start_year, end_year):
        with xr.open_dataset(path) as ds:
            if varname not in ds.data_vars:
                raise ValueError(f"Variable '{varname}' absent. Available: {list(ds.data_vars)}")
            return standardize_names(ds[varname], start_year, end_year).load()



    def inventory(path):
        out = {}
        for line in Path(path).read_text().splitlines():
            p = line.strip()
            if not p: continue
            m = re.match(r"pr_Amon_(.+?)_(historical|ssp245)_(r\d+i\d+p\d+f\d+)_(\w+?)_", Path(p).name)
            if not m: raise ValueError(p)
            key = (m[1], m[3], m[4])
            if key in out: raise ValueError(f"Duplicate {key}")
            out[key] = p
        return out

    def checked_member(path, start, end):
        a = open_model_member(path, "pr", start, end)
        expected = np.arange(start, end + 1)
        years = np.asarray(a.year.values)
        if not np.array_equal(years, expected):
            raise ValueError(f"Missing/duplicate years; missing={np.setdiff1d(expected, years).tolist()}")
        values = a.values
        if not np.isfinite(values).any(axis=(1, 2)).all():
            raise ValueError("At least one year has no finite precipitation data")
        return values, a.lat.values, a.lon.values


    import csv
    from collections import defaultdict
    import zlib

    def plans_for(k, repeats, sizes, draws, seed):
        rng=np.random.default_rng(seed)
        for _ in range(repeats):
            order=rng.permutation(k)
            a,b=np.array_split(order,2)
            for A,B in [(a,b),(b,a)]:
                weights=[]
                for n in sizes:
                    # Subsampling WITHOUT replacement: N distinct independent members.
                    w=np.zeros((draws,len(B)),np.float32)
                    if n==len(B):
                        w=np.full((1,len(B)),1/n,np.float32)
                    else:
                        for j in range(draws):
                            w[j,rng.choice(len(B),n,replace=False)]=1/n
                    weights.append(w)
                yield A,B,weights

    def calculate(x, mask, plans, sizes, chunk):
        # time-centering each member is equivalent to Pearson centering.
        m,t,ny,nx=x.shape
        x=x.reshape(m,t,-1)
        ids=np.flatnonzero(mask.ravel())
        th=np.zeros((len(sizes),ny*nx),np.float64)
        em=np.zeros_like(th)
        counts=np.zeros_like(th)
        for A,B,weights in plans:
            for i in range(0,len(ids),chunk):
                ix=ids[i:i+chunk]
                a=x[np.ix_(A,np.arange(t),ix)].astype(np.float64)
                b=x[np.ix_(B,np.arange(t),ix)].astype(np.float32)
                a-=a.mean(axis=1,keepdims=True)
                b-=b.mean(axis=1,keepdims=True)
                ref=a.mean(axis=0)
                vref=(ref**2).mean(axis=0)
                noise=((a-ref)**2).mean(axis=(0,1))*len(A)/(len(A)-1)
                signal=np.maximum(vref-noise/len(A),0)
                # Finite independent reference correction, no fitted parameter.
                for j,(n,w) in enumerate(zip(sizes,weights)):
                    den=np.sqrt((signal+noise/n)*(signal+noise/len(A)))
                    pred=np.divide(signal,den,out=np.full_like(signal,np.nan),where=den>0)
                    sums=np.zeros(len(ix)); num=np.zeros(len(ix))
                    for k in range(0,len(w),64):
                        z=(w[k:k+64] @ b.reshape(len(B),-1)).reshape(-1,t,len(ix))
                        cov=np.einsum("btc,tc->bc",z,ref)/t
                        denom=np.sqrt((z*z).mean(axis=1)*vref)
                        r=np.divide(cov,denom,out=np.full_like(cov,np.nan),where=denom>0)
                        sums+=np.nansum(r,axis=0); num+=np.isfinite(r).sum(axis=0)
                    obs=np.divide(sums,num,out=np.full_like(sums,np.nan),where=num>0)
                    ok=np.isfinite(pred)&np.isfinite(obs)
                    th[j,ix[ok]]+=pred[ok]; em[j,ix[ok]]+=obs[ok]; counts[j,ix[ok]]+=1
            print("Completed split",len(A),len(B),flush=True)
        return tuple(np.divide(z,counts,out=np.full_like(z,np.nan),where=counts>0).reshape(len(sizes),ny,nx) for z in (th,em))


    def plot(out):
        files=sorted(out.glob("smile_*.nc"))
        if not files: raise ValueError("No cached SMILE files")
        panels=[]
        for f in files:
            with xr.open_dataset(f) as ds:
                x=ds.theory.values.ravel(); y=ds.bootstrap.values.ravel()
                w=np.broadcast_to(np.cos(np.deg2rad(ds.lat.values))[None,:,None],ds.theory.shape).ravel()
                ok=np.isfinite(x)&np.isfinite(y)&(w>0)
                x,y,w=x[ok],y[ok],w[ok]
                if len(x)<2: raise ValueError(f"Too few valid points: {f}")
                slope,intercept=np.polyfit(x,y,1,w=np.sqrt(w)) if np.ptp(x)>0 else (np.nan,np.nan)
                bias=np.average(y-x,weights=w)
                mae=np.average(abs(y-x),weights=w)
                rmse=np.sqrt(np.average((y-x)**2,weights=w))
                panels.append((ds.attrs["model"],ds.attrs["members"],x,y,slope,intercept,bias,mae,rmse))
        panels.sort(key=lambda q:(-q[1],q[0]))
        fig,axes=plt.subplots((len(panels)+2)//3,3,figsize=(10,3.4*((len(panels)+2)//3)),layout="constrained",squeeze=False)
        ymin=min(-.05,min(float(q[3].min()) for q in panels)-.01)
        hbs=[]
        for i,(ax,q) in enumerate(zip(axes.flat,panels)):
            name,k,x,y,slope,intercept,bias,mae,rmse=q
            hb=ax.hexbin(x,y,gridsize=55,extent=(0,1,ymin,1),mincnt=1,cmap="viridis")
            hbs.append(hb)
            ax.plot([0,1],[0,1],"k--",lw=1)
            ax.plot([0,1],[intercept,intercept+slope],color="tomato",lw=1)
            ax.set(xlim=(0,1),ylim=(ymin,1),title=f"{chr(97+i)}  {name} (K={k})")
            ax.text(.04,.96,f"Slope = {slope:.3f}\nBias = {bias:.3f}\nMAE = {mae:.3f}\nRMSE = {rmse:.3f}",transform=ax.transAxes,va="top",fontsize=8,bbox=dict(facecolor="white",alpha=.85,edgecolor="none"))
        norm=LogNorm(vmin=1,vmax=max(2,max(float(h.get_array().max()) for h in hbs)))
        for h in hbs: h.set_norm(norm)
        for ax in list(axes.flat)[len(panels):]: ax.set_visible(False)
        fig.supxlabel("Theoretical recoverability")
        fig.supylabel("Empirical recoverability")
        fig.colorbar(hbs[0],ax=list(axes.flat)[:len(panels)],label="Grid-cell × N count",shrink=.8)
        fig.savefig(out/"Figure6.png",dpi=300)
        fig.savefig(out/"Figure6.pdf")
        plt.close(fig)
        with (out/"statistics.csv").open("w") as f:
            writer=csv.writer(f); writer.writerow(["model","members","slope","intercept","bias","MAE","RMSE"])
            for name,k,x,y,*stats in panels: writer.writerow([name,k,*stats])

    def main():
        p=argparse.ArgumentParser(description="Figure analysis")
        p.add_argument("--hist",default="hist_sims")
        p.add_argument("--out",default="reviewer2_smile")
        p.add_argument("--min-members",type=int,default=40)
        p.add_argument("--exclude",nargs="*",default=["NorCPM1"])
        p.add_argument("--sizes",nargs="+",type=int,default=[1,2,5,10,15,20])
        p.add_argument("--splits",type=int,default=20)
        p.add_argument("--boot",type=int,default=1000)
        p.add_argument("--chunk",type=int,default=128)
        p.add_argument("--seed",type=int,default=42)
        p.add_argument("--plot-only",action="store_true")
        p.add_argument("--inventory-only",action="store_true")
        p.add_argument("--grouping", choices=["strict","family"], default="strict",
                       help="family pools physical/forcing configurations; sensitivity only")
        p.add_argument("--models", nargs="+", default=["CESM2-LE","CanESM5","GISS-E2-1-G","MIROC6","MPI-ESM1-2-LR","ACCESS-ESM1-5"])
        args=p.parse_args()
        if min(args.sizes)<1 or min(args.splits,args.boot,args.chunk)<1: p.error("Positive sizes and counts required")
        out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
        if args.plot_only: plot(out); return
        groups=defaultdict(list)
        for (model,variant,grid),path in inventory(args.hist).items():
            config=re.sub(r"^r\d+","",variant)
            if model not in args.models or model in args.exclude:
                continue
            if model == "CESM2-LE":
                config = "LE"
            elif args.grouping == "family":
                config = "pooled"
            groups[(model,config,grid)].append((variant,path))
        print("Inventory before minimum-member filtering:", flush=True)
        for k,v in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
            print(k, len(v), "eligible" if len(v)>=args.min_members else "below threshold", flush=True)
        if args.grouping == "family":
            print("WARNING: pooled physical/forcing configurations are not strict SMILEs.", flush=True)
        groups={k:v for k,v in groups.items() if len(v)>=args.min_members}
        for k,v in sorted(groups.items()): print(k,len(v),flush=True)
        if args.inventory_only: return
        if not groups: raise ValueError("No eligible SMILE")
        if list(out.glob("smile_*.nc")): raise ValueError("Use a fresh --out directory or --plot-only to avoid mixing runs")
        with (out/"members.csv").open("w") as f:
            writer=csv.writer(f); writer.writerow(["model","config","grid","variant","path","status"])
            for key,records in sorted(groups.items()):
                xs=[]; lat=lon=None
                for variant,path in sorted(records):
                    try:
                        x,la,lo=checked_member(path,1940,2014)
                        if lat is not None and not (np.array_equal(lat,la) and np.array_equal(lon,lo)): raise ValueError("Grid mismatch")
                        lat,lon=la,lo
                        xs.append(x)
                        status="retained"
                    except Exception as e:
                        status=str(e); print("SKIP",path,status,flush=True)
                    writer.writerow([*key,variant,path,status]); f.flush()
                k=len(xs)
                if k<args.min_members or k//2<max(args.sizes):
                    print("Excluded configuration after checks",key,k,flush=True); continue
                x=np.stack(xs); del xs
                mask=np.isfinite(x).all(axis=(0,1))
                if not mask.any(): raise ValueError(f"No complete grid cells: {key}")
                area=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],mask.shape)
                seed=zlib.crc32(str(key).encode(),args.seed)
                plans=list(plans_for(k,args.splits,args.sizes,args.boot,seed))
                th,em=calculate(x,mask,plans,args.sizes,args.chunk)
                ds=xr.Dataset({"theory":(("N","lat","lon"),th),"bootstrap":(("N","lat","lon"),em),
                               "common_mask":(("lat","lon"),mask.astype("int8"))},
                              coords=dict(N=args.sizes,lat=lat,lon=lon),
                              attrs=dict(model=key[0],configuration=key[1],grid=key[2],members=k,
                                         partitions=args.splits,draws=args.boot,seed=args.seed,
                                         area_fraction=float(area[mask].sum()/area.sum()),
                                         sampling="without replacement; calibration-only corrected SNR", grouping=args.grouping))
                ds.to_netcdf(out/("smile_"+"_".join(key)+".nc"))
                del x,plans,ds
        if not list(out.glob("smile_*.nc")):
            raise ValueError("No ensemble passed actual data checks; inspect members.csv")
        plot(out)


    if run_main:
        main()
    else:
        return checked_member, calculate, inventory

def figure7():
    """Matched historical and future members; model-stratified cross-validation."""
    from matplotlib.colors import LogNorm
    read, calculate, inventory = figure6(False)
    hist, future = inventory('hist_sims'), inventory('ssp245_sims')
    keys = sorted(hist.keys() & future.keys())
    records, arrays = [], [[], []]
    lat = lon = None
    for key in keys:
        try:
            h, la, lo = read(hist[key], 1940, 2014)
            f, lb, lc = read(future[key], 2026, 2100)
            if not (np.array_equal(la, lb) and np.array_equal(lo, lc)):
                raise ValueError('Historical and future grids differ')
            if lat is not None and not (np.array_equal(lat, la) and np.array_equal(lon, lo)):
                raise ValueError('Grid differs from reference')
        except ValueError as exc:
            print('Excluded', key, exc)
            continue
        lat, lon = la, lo
        records.append(key)
        arrays[0].append(h); arrays[1].append(f)
    if len(records) < 4:
        raise ValueError('Insufficient matched members')
    arrays = [np.stack(a) for a in arrays]
    mask = np.isfinite(arrays[0]).all(axis=(0, 1)) & np.isfinite(arrays[1]).all(axis=(0, 1))
    groups = {}
    for i, key in enumerate(records):
        groups.setdefault(key[0], []).append(i)
    rng = np.random.default_rng(42)
    sizes = [1, 2, 5, 10, 15, 20]
    plans = []
    for _ in range(20):
        a, b = [], []
        for group in groups.values():
            order = rng.permutation(group)
            cut = len(order)//2 + (int(rng.integers(2)) if len(order)%2 else 0)
            a.extend(order[:cut]); b.extend(order[cut:])
        for A, B in [(a,b),(b,a)]:
            if min(len(A),len(B)) < 2:
                raise ValueError('Insufficient members in partition')
            weights = [np.array([rng.multinomial(n, np.full(len(B),1/len(B)))/n for _ in range(1000)],dtype=np.float32) for n in sizes]
            plans.append((np.array(A),np.array(B),weights))
    fig, axes = plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    bins = []
    for ax, data, title in zip(axes, arrays, ['a | Historical (1940–2014)', 'b | SSP2-4.5 (2026–2100)']):
        th, em = calculate(data, mask, plans, sizes, 128)
        w = np.broadcast_to(np.cos(np.deg2rad(lat))[None,:,None], th.shape)
        ok = np.isfinite(th)&np.isfinite(em)&(w>0)
        x,y,w = th[ok],em[ok],w[ok]
        slope, intercept = np.polyfit(x,y,1,w=np.sqrt(w))
        bias = np.average(y-x,weights=w)
        mae = np.average(abs(y-x),weights=w)
        rmse = np.sqrt(np.average((y-x)**2,weights=w))
        hb = ax.hexbin(x,y,gridsize=55,extent=(0,1,-.2,1),mincnt=1,cmap='viridis')
        bins.append(hb)
        ax.plot([0,1],[0,1],'k--',lw=1,label='1:1')
        ax.plot([0,1],[intercept,intercept+slope],color='tomato',lw=1,label='Weighted fit')
        ax.set(xlim=(0,1),ylim=(-.2,1),title=title,xlabel='Theoretical recoverability',ylabel='Bootstrap recoverability')
        ax.text(.04,.96,f'Slope = {slope:.3f}\nIntercept = {intercept:.3f}\nBias = {bias:.3f}\nMAE = {mae:.3f}\nRMSE = {rmse:.3f}',transform=ax.transAxes,va='top',fontsize=8)
        ax.legend(loc='lower right',frameon=False)
    norm = LogNorm(1,max(2,max(float(h.get_array().max()) for h in bins)))
    for h in bins: h.set_norm(norm)
    fig.colorbar(bins[0],ax=axes,label='Grid-cell × N count')
    for ext in ('png','pdf'): fig.savefig('Figure7.'+ext,dpi=400,bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    parser.add_argument('--figures',type=int,nargs='+',choices=range(1,8),default=list(range(1,8)))
    args = parser.parse_args()
    os.chdir(args.data_dir)
    for n in args.figures:
        print(f'Generating Figure {n}',flush=True)
        sys.argv = [sys.argv[0]]
        if n == 5: sys.argv += ['--output-dir','figure5_final']
        if n == 6: sys.argv += ['--grouping','family','--out','figure6_final']
        with plt.rc_context():
            globals()[f'figure{n}']()
        plt.close('all')

if __name__ == '__main__':
    main()
