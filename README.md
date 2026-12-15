# Recoverability-of-externally-forced-regional-climate-responses
 Predicting when and where climate change becomes robustly detectable
Ramdane Alkama, Jérôme Ogée, Didier Swingedouw, Giovanni Forzieri, Hervé Douville, Bertrand Decharme, Christine Delire, Fabio D’Andrea, Gilles Ramstein and Ayoub Zeroual.

This repository accompanies the article *Predicting when and where climate change becomes robustly detectable*. The Python script `main_7figures.py` brings together the analysis and plotting routines for the seven main-text figures. The workflow quantifies the temporal recoverability of externally forced regional climate responses as a function of the local signal-to-noise ratio (SNR) and ensemble size.

## 1. Software requirements

Python 3, Climate Data Operators (CDO), and the Python packages listed in `requirements.txt` are required. Install the Python dependencies in a dedicated environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Cartopy requires Natural Earth coastline data, which may be downloaded automatically on first use. Large ensemble calculations require substantial memory, disk space and processing time.

## 2. Data acquisition

Download the monthly atmospheric variables from the CMIP6 archive (ESGF) and the CESM2 Large Ensemble archive. Use the model and member inventory in Extended Data Table 1 of the article; do not substitute a different ensemble without documenting the change.

| Dataset | Variables / experiments | Coverage |
| --- | --- | --- |
| CMIP6 historical, including CESM2-LE | `pr`, `tas`, `psl` | 1940–2014; from 1850 for emergence |
| CMIP6 SSP2-4.5 | `pr`, `tas`, `psl` as required | 2015–2100 |
| CMIP6 DAMIP | `pr`: `hist-GHG`, `hist-aer`, `hist-nat` and historical | 1940–2014 |
| ERA5 (Copernicus Climate Data Store) | `tp`, `t2m`, `msl` | 1940–2014 |
| CRU TS and GPCC | `pre`, `precip` | 1940–2014 |
| ISIMIP | Bias-corrected historical and SSP2 annual population | 1850–2100 |

The historical ensemble comprises 782 realisations from 65 model configurations, including 100 CESM2-LE members. Future analyses use 324 SSP2-4.5 realisations. The DAMIP comparison uses nine common models and 163 historical, 75 GHG, 55 aerosol and 77 natural-forcing realisations. CRU TS and GPCC support supplementary observational sensitivity analyses.

## 3. Preprocessing

Merge chronological file segments for each model, experiment and member. Retain the original CMIP6 identifiers in filenames. Convert monthly data to annual means using a consistent calendar and appropriate treatment of precipitation units and accumulation periods. The exact original temporal aggregation commands were not supplied; verify them against the archived annual files before attempting numerical replication.

Conservatively remap all climate fields onto the common 2° × 2° latitude–longitude grid using CDO. The supplied `targetgrid` file contains:

```text
gridtype=lonlat
xsize=180
ysize=90
xfirst=-179.
yfirst=-89.
xinc=2
yinc=2
```

Example commands for monthly mean fields:

```bash
cdo mergetime segment1.nc segment2.nc merged.nc
cdo remapcon,targetgrid merged.nc remapped.nc
cdo yearmean remapped.nc annual.nc
```

These are illustrative commands, not a reconstruction of the original preprocessing history. Check that annual files contain exactly one record per year, consistent units, and matching coordinates. 

## 4. Input files

Place annual NetCDF files and diagnostic products in a data directory with the following layout. The names follow the original plotting scripts.

```text
data/
  pr_Amon_*historical*_annual_2deg_period.nc
  era5_pr_1940_2025Regrid2d.nc
  ERA5_tas_yearly_2degGrid_1940_2025.nc
  ERA5_slp_yearly_2degGrid_1940_2025.nc
  bootstrap_results.txt
  pr_Nreq_bootstrap_Percentile5_r0.7.nc
  PR_ToD_expanding_invSNR_thresholds.nc
  population_histsoc_ssp2_biascorrected_1850_2100_2deg_annual.nc
  hist_sims   
  ssp245_sims
  ghglist
  aerlist
  natlist
  TAS/
    tas_Amon_*historical*.nc
    tas_Nreq_bootstrap_Percentile5_r0.95.nc
  PSL/
    psl_Amon_*historical*.nc
    psl_Nreq_bootstrap_Percentile5_r0.7.nc
```

The five (hist_sims, ssp245_sims, ghglist, aerlist,  natlist) inventory files are plain text, with one annual NetCDF path per line, relative to the data directory or absolute. The SSP2-4.5 and historical inventories must use matching model, variant and grid identifiers for Figure 7. Keep DAMIP and future files outside the root historical precipitation glob. The historical inventory must contain the full historical ensemble, not just the nine DAMIP models.

The supplied plotting routines require the following **precomputed diagnostics** use bootstrap.py and emergence.py as described bellow:

- `bootstrap_results.txt`: whitespace-separated columns `n_members`, `mean_corr`, `std_corr`, `p5`, `p95`, without an uncommented header.
- Three ensemble-size maps containing `optimal_members` on the common grid (1000 bootstrap draws and a fifth-percentile criterion)
- `PR_ToD_expanding_invSNR_thresholds.nc`: `end_year`, `lat`, `lon`, and variables `first_end_year_invSNR_lt_<threshold>` and `global_area_fraction_invSNR_lt_<threshold>` for thresholds 1, 3, 5, 10 and 30. 
- Population file containing `total_population` as annual grid-cell counts, with integer years and matching spatial coordinates.

The bootstrap and emergence diagnostic generation scripts were supplied in the bootstrap.py and emergence.py thus should run before the main7_figures.py in order to generate necessary input files such as bootstrap_results.txt, pr_Nreq_bootstrap_Percentile5_r0.7.nc, psl_Nreq_bootstrap_Percentile5_r0.7.nc, tas_Nreq_bootstrap_Percentile5_r0.95.nc and PR_ToD_expanding_invSNR_thresholds.nc

## 5. Generate the figures

```bash
python main_7figures.py --data-dir data
```

To generate selected figures:

```bash
python main_7figures.py --data-dir data --figures 1 3 5
```

PNG and PDF files are written in the data directory. Figures 5 and 6 are saved in `figure5_final/` and `figure6_final/`, respectively, together with intermediate diagnostics. Use a fresh Figure 6 output directory for a new calculation to avoid mixing cached results.

| Figure | Analysis |
| --- | --- |
| 1 | Individual and ensemble-mean precipitation correlations, leave-one-model-out comparison and bootstrap convergence |
| 2 | Regional SNR, empirical sampling requirements and analytical scaling |
| 3 | ERA5 agreement for precipitation, temperature and sea-level pressure |
| 4 | First crossing of inverse-SNR thresholds and area and population fractions |
| 5 | DAMIP recoverability, forcing correspondence and classification stability |
| 6 | Independent validation in six historical model ensembles |
| 7 | Matched historical and future precipitation validation using model-stratified disjoint subsets |

## 6. Statistical framework

The forced response is estimated by the ensemble mean. SNR is the temporal variance of this response divided by the mean temporal variance of individual residuals. In a pooled multi-model ensemble, residuals also include structural departures from the common response. Expected recoverability is `sqrt(N*SNR/(1+N*SNR))`; the theoretical sampling requirement for target correlation `r` is `r**2/((1-r**2)*SNR)`. The empirical fifth-percentile criterion is more conservative than this expectation. Figure 5 accounts for residual variance in finite ensemble means. Figures 6 and 7 use independent calibration and validation subsets and account for finite reference size.

## 7. Citation

Please cite the accompanying article by Alkama et al., *Predicting when and where climate change becomes robustly detectable*, when using these routines.
