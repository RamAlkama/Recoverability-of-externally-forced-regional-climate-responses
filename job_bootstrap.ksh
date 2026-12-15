#!/bin/ksh -vx
#SBATCH --job-name=Nreq
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=zen4
#SBATCH --mem=16GB ##32GB
#SBATCH --time=7-00:00:00

# ==========================
# ENVIRONNEMENT CONDA
# ==========================
export HOME_ANACONDA=/home/anaconda3
source $HOME_ANACONDA/etc/profile.d/conda.sh

# ==========================
# REPERTOIRE DE TRAVAIL
# ==========================
cd /data/CMIP6/pr_hist_only || exit 1

echo "===================================="
echo "Job ID      : $SLURM_JOB_ID"
echo "Node        : $(hostname)"
echo "Directory   : $(pwd)"
echo "Start time  : $(date)"
echo "===================================="

echo "Python version:"
$HOME_ANACONDA/bin/python --version

echo "Nombre de fichiers disponibles:"
ls pr_Amon_*_annual_2deg_period.nc | wc -l

# ==========================
# PARAMETRES
# ==========================
PERCENTILE=5
STARTYR=1940
ENDYR=2014

NBOOT=1000
NMAX=1500
STEP=1

THRESHOLD=0.7
SEED=42

# ==========================
# EXECUTION
# ==========================
$HOME_ANACONDA/bin/python bootstrap.py \
    --percentile ${PERCENTILE} \
    --startyr ${STARTYR} \
    --endyr ${ENDYR} \
    --nboot ${NBOOT} \
    --nmax ${NMAX} \
    --step ${STEP} \
    --threshold ${THRESHOLD} \
    --seed ${SEED}

RET=$?

echo "===================================="
echo "End time : $(date)"
echo "Return code : ${RET}"
echo "===================================="

exit ${RET}
