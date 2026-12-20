#!/bin/bash
#SBATCH -J yin-dnalib_cal
#SBATCH -p priority
#SBATCH -A prio_skr2
#SBATCH -c 1
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err
#SBATCH --exclude=a1132u18n02
# yin-dnalib null calibration: t-test (simulates), then MWU on the same sims.
module load miniconda
eval "$(conda shell.bash hook)"; conda activate tz || exit 1
R=/nfs/roberts/project/pi_skr2/mcn26/tabula-rasa
export PYTHONPATH=$R:${PYTHONPATH:-}
test -f $R/analyses/simulation/dnalib/output/yin-dnalib_calibration.json || { echo "no calibration json"; exit 1; }
cd $R/analyses/simulation/activity_calibration/seelig
python seelig_calibration_ttest_all_cell_types.py all yin-dnalib || exit $?
python seelig_calibration_mwu_followup.py all yin-dnalib || exit $?
echo "YIN-DNALIB CAL DONE"
