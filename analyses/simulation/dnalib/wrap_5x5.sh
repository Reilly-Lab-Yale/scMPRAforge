#!/bin/bash
#SBATCH -J yin-dnalib_5x5
#SBATCH -p priority
#SBATCH -A prio_skr2
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err
# yin-dnalib 5x5 benchmark: create, MWU, metrics, t-test, KS, cell-type specificity.
module load miniconda
eval "$(conda shell.bash hook)"; conda activate tz || exit 1
R=/nfs/roberts/project/pi_skr2/mcn26/tabula-rasa
export PYTHONPATH=$R:${PYTHONPATH:-}
test -f $R/analyses/simulation/dnalib/output/yin-dnalib_calibration.json || { echo "no calibration json"; exit 1; }
cd $R/analyses/simulation/activity_prc/seelig
python seelig_5x5_activity.py create yin-dnalib || exit $?
python seelig_5x5_activity.py test yin-dnalib || exit $?
python seelig_5x5_activity.py metrics yin-dnalib || exit $?
cd $R/analyses/simulation/activity_prc
python add_ttest.py yin-dnalib || exit $?
python add_counts_tests.py yin-dnalib || exit $?
python ct_specificity.py yin-dnalib || exit $?
echo "YIN-DNALIB 5x5 DONE"
