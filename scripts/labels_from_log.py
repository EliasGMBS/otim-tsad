#!/usr/bin/env python3
"""Lê o log de injeção de anomalias e salva os eventNumbers perturbados.

O log tem linhas como "perturbed event: 90502" (às vezes com códigos de cor ANSI).
Funciona em streaming, então serve também para o jets_wanomalies_deadcells.out (5,3 GB).

Uso:
  python scripts/labels_from_log.py --log /caminho/jets_wanomalies_deadcells.out \
      --out data/deadcells/perturbed_events.npy
"""
from __future__ import annotations

import argparse
import os
import re
import time

import numpy as np

PAT = re.compile(rb"perturbed event:\s*(\d+)")


def read_perturbed(path: str, report_every: int = 2_000_000) -> np.ndarray:
    events = set()
    t0 = time.time()
    with open(path, "rb") as f:                      # binário: mais rápido e imune a encoding
        for i, line in enumerate(f, 1):
            if b"perturbed event" in line:
                m = PAT.search(line)
                if m:
                    events.add(int(m.group(1)))
            if i % report_every == 0:
                print(f"  {i/1e6:.0f} M linhas, {len(events)} eventos únicos, {time.time()-t0:.0f}s", flush=True)
    return np.array(sorted(events), dtype="int64")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True, help=".npy com os eventNumbers perturbados (ordenados, únicos)")
    args = ap.parse_args(argv)

    ev = read_perturbed(args.log)
    if len(ev) == 0:
        raise SystemExit("nenhuma linha 'perturbed event' encontrada: confira o arquivo de log")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, ev)
    print(f"{len(ev)} eventos perturbados únicos, de {ev.min()} a {ev.max()} -> {args.out}")


if __name__ == "__main__":
    main()
