#!/bin/bash
#SBATCH --job-name=yin-dnalib_cal
#SBATCH --partition=priority
#SBATCH --account=prio_skr2
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
module load miniconda
conda activate tz || exit 1
export PYTHONPATH=/nfs/roberts/project/pi_skr2/mcn26/tabula-rasa
python calibrate_delivery.py
rc=$?
echo "EXITING SHELL (rc=$rc)"
exit $rc
