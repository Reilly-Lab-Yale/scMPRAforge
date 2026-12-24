#!/bin/bash
# Parse every library listed in libraries.txt (one "DATASET LIBRARY" per line), one array task each.
# Submit from the working directory: sbatch --array=1-18 code/parse.sh
#SBATCH -J scmpra_parse
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 6:00:00
#SBATCH -o logs/parse_%a.out
set -euo pipefail
export SCMPRA_WORK=$PWD
read -r dataset library < <(sed -n "${SLURM_ARRAY_TASK_ID}p" libraries.txt)
"${PYTHON:-python}" code/preprocess.py parse "$dataset" "$library" --cores "$SLURM_CPUS_PER_TASK"
