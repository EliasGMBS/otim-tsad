#!/bin/bash
# Reproduz os dados do trabalho do zero: download -> extração -> rótulos -> janelas -> baselines.
# Uso: bash reproduce_data.sh [pasta_dos_AODs]   (padrão: ~/AOD_deadcells)
set -e
AOD="${1:-$HOME/AOD_deadcells}"
OUT="data/deadcells"
bash scripts/download_aod.sh deadcells "$AOD"
python diag/checa_root.py "$AOD"
python scripts/extract_aod.py    --aod-dir "$AOD" --out "$OUT/events.csv"
python scripts/labels_from_log.py --log "$AOD/jets_wanomalies_deadcells.out" --out "$OUT/perturbed_events.npy"
python scripts/build_windows.py  --events "$OUT/events.csv" --labels "$OUT/perturbed_events.npy" --out "$OUT"
python -m diag.sanity "$OUT"
