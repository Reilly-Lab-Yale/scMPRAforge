#!/bin/bash
#SBATCH -J scmpra-v2-disk
#SBATCH -p priority
#SBATCH -A prio_skr2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

REPO=/nfs/roberts/project/pi_skr2/mcn26/tabula-rasa
cd "$REPO/analyses/preprocessing/schema_v2_migrate"

module reset
module load miniconda
conda activate tz
# strict mode only from here: the tz activation script has a failing probe
set -euo pipefail
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# no arguments: migrate, then verify.  --dry-run: print mappings.  --verify-only: verify.
if [ "${1:-}" != "--verify-only" ]; then
    python -u migrate_primary.py "$@"
fi
if [ "$#" -eq 0 ] || [ "${1:-}" = "--verify-only" ]; then
    python -u verify_migration.py
fi
