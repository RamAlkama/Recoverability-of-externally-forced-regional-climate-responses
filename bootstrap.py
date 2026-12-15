#!/usr/bin/env python3
import time
import argparse
import glob
import numpy as np
import xarray as xr


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calcule Nreq par bootstrap pour atteindre un seuil de corrélation."
    )

    parser.add_argument("--percentile", type=float, default=50)
    parser.add_argument("--startyr", type=str, default="1940")
    parser.add_argument("--endyr", type=str, default="2014")
    parser.add_argument("--nboot", type=int, default=1000)
    parser.add_argument("--nmax", type=int, default=1500)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pattern", type=str, default="pr_Amon_*_annual_2deg_period.nc")
    parser.add_argument("--varname", type=str, default="pr")
    parser.add_argument("--fail-value", type=float, default=9999)

    return parser.parse_args()


def load_data(args):
    files = sorted(glob.glob(args.pattern))

    print("Nombre de fichiers trouvés :", len(files))

    if len(files) == 0:
        raise RuntimeError(f"Aucun fichier trouvé avec le motif : {args.pattern}")

    members = []
    failed = []
    lat = None
    lon = None

    for f in files:
        try:
            with xr.open_dataset(f) as ds:
                da = ds[args.varname]
                da = da.sel(time=slice(args.startyr, args.endyr))
                da = da.groupby("time.year").mean("time")

                if lat is None:
                    lat = da.lat.values
                    lon = da.lon.values

                members.append(da.values)

        except Exception as e:
            failed.append((f, str(e)))
            print("FAILED:", f)
            print("   erreur:", e)

    print("Nombre de membres chargés :", len(members))
    print("Nombre de fichiers échoués :", len(failed))

    if len(members) == 0:
        raise RuntimeError("Aucun membre chargé.")

    data = np.stack(members, axis=0)

    print("Shape data :", data.shape)
    print("NaN total :", np.isnan(data).sum())
    print("Fraction NaN :", np.isnan(data).mean())
    print("Min data :", np.nanmin(data))
    print("Max data :", np.nanmax(data))

    return data, lat, lon


def spatial_corr(sample, ref):
    sample_mean = np.nanmean(sample, axis=0)
    ref_mean = np.nanmean(ref, axis=0)

    sample_anom = sample - sample_mean
    ref_anom = ref - ref_mean

    num = np.nansum(sample_anom * ref_anom, axis=0)

    den = np.sqrt(
        np.nansum(sample_anom**2, axis=0)
        *
        np.nansum(ref_anom**2, axis=0)
    )

    corr = np.full(den.shape, np.nan, dtype=np.float32)
    valid = den > 0
    corr[valid] = num[valid] / den[valid]

    return corr


def main():
    start = time.perf_counter()
    args = parse_args()

    print("PARAMÈTRES")
    print("percentile :", args.percentile)
    print("startyr :", args.startyr)
    print("endyr :", args.endyr)
    print("nboot :", args.nboot)
    print("nmax :", args.nmax)
    print("step :", args.step)
    print("threshold :", args.threshold)
    print("seed :", args.seed)
    print("pattern :", args.pattern)

    outfile = (f"pr_Nreq_bootstrap_Percentile{args.percentile}_r{args.threshold}.nc")

    print("Loading...")
    data, lat, lon = load_data(args)

    n_members, nt, nlat, nlon = data.shape
    print("n_members, nt, nlat, nlon =", n_members, nt, nlat, nlon)

    ref = np.nanmean(data, axis=0)

    print("Test corr(ref, ref)...")
    corr_ref = spatial_corr(ref, ref)
    print("corr_ref NaN :", np.isnan(corr_ref).sum())
    print("corr_ref min :", np.nanmin(corr_ref))
    print("corr_ref max :", np.nanmax(corr_ref))

    optimal_n = np.full((nlat, nlon), np.nan, dtype=np.float32)

    rng = np.random.default_rng(args.seed)

    iteratum = np.arange(1, args.nmax + 1, args.step)

    for n in iteratum:
        print("Processing n =", n)

        corrs_boot = np.empty((args.nboot, nlat, nlon), dtype=np.float32)

        for b in range(args.nboot):
            idx = rng.integers(0, n_members, size=n)
            sample = np.nanmean(data[idx], axis=0)
            corrs_boot[b, :, :] = spatial_corr(sample, ref)

        percentile_map = np.nanpercentile(corrs_boot, args.percentile, axis=0)

        mask = (percentile_map >= args.threshold) & np.isnan(optimal_n)
        optimal_n[mask] = n

        n_converged = np.sum(~np.isnan(optimal_n))
        n_total = nlat * nlon

        print(
            f"Convergés : {n_converged}/{n_total} "
            f"({100 * n_converged / n_total:.2f}%)"
        )

        if n_converged == n_total:
            print("Tous les pixels ont convergé. Arrêt anticipé.")
            break

    optimal_n[np.isnan(optimal_n)] = args.fail_value

    ds_out = xr.Dataset(
        {
            "optimal_members": (("lat", "lon"), optimal_n)
        },
        coords={
            "lat": lat,
            "lon": lon
        },
        attrs={
            "description": "Nombre optimal de membres pour atteindre un seuil de corrélation.",
            "percentile": args.percentile,
            "threshold": args.threshold,
            "nboot": args.nboot,
            "nmax": args.nmax,
            "step": args.step,
            "seed": args.seed,
            "startyr": args.startyr,
            "endyr": args.endyr,
            "fail_value": args.fail_value,
            "n_members_loaded": n_members,
        }
    )

    ds_out["optimal_members"].attrs["long_name"] = "Optimal ensemble size"
    ds_out["optimal_members"].attrs["fail_value"] = args.fail_value

    ds_out.to_netcdf(outfile)

    print("Saved:", outfile)

    end = time.perf_counter()
    print(f"Temps total d'exécution : {end - start:.2f} secondes")


if __name__ == "__main__":
    main()
