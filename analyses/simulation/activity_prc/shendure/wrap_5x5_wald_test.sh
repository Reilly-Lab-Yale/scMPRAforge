#!/bin/bash
#SBATCH -p priority
#SBATCH -A prio_skr2
#SBATCH -c 4
#SBATCH --mem=128G
#SBATCH -t 10:00:00
#SBATCH -J shend_5x5_wald
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

module load miniconda
conda activate tz
module load CUDA cuDNN

cd /nfs/roberts/project/pi_skr2/mcn26/tabula-rasa/analyses/simulation/activity_prc/shendure

python shendure_5x5_activity.py wald_precomp
python shendure_5x5_activity.py test
python shendure_5x5_activity.py metrics
