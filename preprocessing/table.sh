#!/bin/bash
# Build and validate the three tables. Submit from the working directory: sbatch code/table.sh
#SBATCH -J scmpra_table
#SBATCH -c 4
#SBATCH --mem=150G
#SBATCH -t 2:00:00
#SBATCH --array=0-2
#SBATCH -o logs/table_%a.out
set -euo pipefail
export SCMPRA_WORK=$PWD
datasets=(zhao lalanne yin)
d=${datasets[$SLURM_ARRAY_TASK_ID]}
"${PYTHON:-python}" code/preprocess.py table "$d"
"${PYTHON:-python}" code/preprocess.py validate "$d"
