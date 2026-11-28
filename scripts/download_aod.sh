#!/bin/bash
# Baixa os AODs de um cenário e o log de perturbações do link público da Laura (CERNBox).
# Uso: bash scripts/download_aod.sh deadcells ~/AOD_deadcells
# Arquivos já inteiros são pulados; downloads interrompidos são retomados (wget -c).
set -u
CEN="${1:?cenário, ex.: deadcells}"
DEST="${2:?pasta de destino}"
BASE="https://cernbox.cern.ch/remote.php/dav/public-files/0ujGFkqeUfArvqL/anomaly/100k_events"
case "$CEN" in
  deadcells) LOG="jets_wanomalies_deadcells.out" ;;
  *) echo "cenário sem log conhecido: $CEN (só deadcells é usado no trabalho)"; exit 1 ;;
esac
mkdir -p "$DEST" && cd "$DEST" || exit 1
ok() { python - "$1" 2>/dev/null <<'PY'
import sys, uproot
t = uproot.open(sys.argv[1])["CollectionTree"]; n = t.num_entries
t["EventInfoContainer_Events.eventNumber"].array(entry_start=n-1, entry_stop=n)
PY
}
for i in $(seq 0 131); do
  f="jets.AOD.$i.root"
  if [ -f "$f" ] && ok "$f"; then echo "ok        $f"; continue; fi
  [ -f "$f" ] && rm -f "$f"          # arquivo cortado: baixa do zero
  echo "baixando  $f"
  for t in 1 2 3; do wget -q --show-progress -c "$BASE/AOD_$CEN/$f" && ok "$f" && break; rm -f "$f"; sleep 5; done
done
echo "baixando  $LOG (~5 GB)"
wget -q --show-progress -c "$BASE/$LOG"
