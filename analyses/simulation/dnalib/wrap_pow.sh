#!/bin/bash
#SBATCH -J yin-dnalib_pow
#SBATCH -p priority
#SBATCH -A prio_skr2
#SBATCH -c 1
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err
#SBATCH --exclude=a1132u18n02
# yin-dnalib activity power: t-test and MWU arms.
module load miniconda
eval "$(conda shell.bash hook)"; conda activate tz || exit 1
R=/nfs/roberts/project/pi_skr2/mcn26/tabula-rasa
export PYTHONPATH=$R:${PYTHONPATH:-}
test -f $R/analyses/simulation/dnalib/output/yin-dnalib_calibration.json || { echo "no calibration json"; exit 1; }
cd $R/analyses/simulation/activity_power/seelig
python seelig_power_ttest_all_cell_types.py all yin-dnalib || exit $?
echo "YIN-DNALIB POW DONE"
