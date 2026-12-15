#!/bin/bash
#SBATCH -J ctspec
#SBATCH -p day
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 2:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -e slurm-%x-%j.err
# Usage: sbatch --job-name=ctspec_<dataset> wrap_ct_specificity.sh <dataset>
module load miniconda
eval "$(conda shell.bash hook)"; conda activate tz
R=/nfs/roberts/project/pi_skr2/mcn26/tabula-rasa
export PYTHONPATH=$R:${PYTHONPATH:-}
cd $R/analyses/simulation/activity_prc
python ct_specificity.py "$1" || exit $?
echo "CTSPEC $1 DONE"
