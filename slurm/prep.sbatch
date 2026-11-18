#!/bin/bash
#SBATCH -J animate-prep
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-01:00
#SBATCH -o slurm/logs/%x-%j.out
# Scan cleanup -> normalize -> manifest -> split -> QA sheet (CPU only; keeps load off the login node).
#   sbatch slurm/prep.sbatch [--captions-csv captions.csv] [--force]
set -euo pipefail
source slurm/common.sh
activate animate
python -m animate.data_prep.prep --config configs/prep.yaml "$@"
echo "QA sheet: $ANIMATE_ROOT/data/qa/prep_contact_sheet.png"
