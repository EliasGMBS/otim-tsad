#!/usr/bin/env python3
"""Extrai features por evento dos AODs do Lorenzetti (um cenário = uma pasta).

Para cada evento salva:
  eventNumber, n_clusters e a média (sobre os clusters do evento) das 9 variáveis
  e, et, eta, phi, reta, rphi, rhad, eratio, weta2 -- na escala física.

Diferenças em relação ao notebook da Laura (de propósito):
  * evento sem cluster -> NaN (não 0); nada de nan_to_num;
  * eventos duplicados (arquivo grande x arquivos pequenos) são removidos;
  * o desvio por evento (sobre 1-3 clusters) não é salvo: as janelas usam só as médias.

Uso:
  python scripts/extract_aod.py --aod-dir /caminho/AOD_deadcells --out data/deadcells/events.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import awkward as ak
import numpy as np
import pandas as pd
import uproot

VARS = ["e", "et", "eta", "phi", "reta", "rphi", "rhad", "eratio", "weta2"]
CLUSTER = "CaloClusterContainer_Clusters"
EVENT = "EventInfoContainer_Events.eventNumber"
SMALL_MAX = 1000  # arquivos com até 1000 eventos são os "pequenos" (500 por job)
STEP = 2000  # eventos por bloco (o arquivo 120 tem 34.496 eventos e 3,2 GB)


def branch_names(tree) -> dict:
    """Mapeia nome curto -> nome do ramo como o uproot enxerga (com ou sem prefixo 'Container/')."""
    keys = tree.keys()
    wanted = {"eventNumber": EVENT, **{v: f"{CLUSTER}.{v}" for v in VARS}}
    found = {}
    for short, full in wanted.items():
        hits = [k for k in keys if k == full or k.endswith("/" + full)]
        if not hits:
            raise KeyError(f"ramo {full} não encontrado; disponíveis com 'Cluster': "
                           f"{[k for k in keys if 'Cluster' in k][:20]}")
        found[short] = hits[0]
    return found


def mean_or_nan(arr) -> np.ndarray:
    """Média por evento de um array irregular; NaN quando o evento não tem cluster."""
    m = ak.mean(arr, axis=1)              # None para listas vazias
    return ak.to_numpy(ak.fill_none(m, np.nan)).astype("float64")


def extract_file(path: str) -> pd.DataFrame:
    tree = uproot.open(path)["CollectionTree"]
    names = branch_names(tree)
    parts = []
    n = tree.num_entries
    # lê ramo a ramo pelo nome exato (os nomes têm "." e confundem a indexação de registros awkward)
    for a in range(0, n, STEP):
        b = min(n, a + STEP)
        get = lambda k: tree[names[k]].array(entry_start=a, entry_stop=b, library="ak")
        ev = get("eventNumber")
        # eventNumber vem como vetor de 1 elemento por evento
        if ev.ndim > 1:
            ev = ak.firsts(ev)
        df = pd.DataFrame({"eventNumber": ak.to_numpy(ev).astype("int64")})
        e = get("e")
        df["n_clusters"] = ak.to_numpy(ak.num(e, axis=1)).astype("int32")
        df["e_mean"] = mean_or_nan(e)
        for v in VARS[1:]:
            df[f"{v}_mean"] = mean_or_nan(get(v))
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["source_file"] = os.path.basename(path)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aod-dir", required=True, help="pasta com os jets.AOD.*.root de um cenário")
    ap.add_argument("--out", required=True, help="arquivo de saída (.csv recomendado; .parquet exige pyarrow)")
    ap.add_argument("--pattern", default="jets.AOD*.root")
    args = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.aod_dir, args.pattern)))
    if not files:
        sys.exit(f"nenhum arquivo {args.pattern} em {args.aod_dir}")
    print(f"{len(files)} arquivos em {args.aod_dir}")

    t0, dfs = time.time(), []
    for i, f in enumerate(files, 1):
        d = extract_file(f)
        dfs.append(d)
        print(f"[{i:3d}/{len(files)}] {os.path.basename(f):24s} {len(d):6d} eventos "
              f"({int(d.eventNumber.min())}-{int(d.eventNumber.max())})  {time.time() - t0:6.0f}s", flush=True)
    df = pd.concat(dfs, ignore_index=True)

    # Cobertura do log: o log de perturbações só cobre os jobs dos arquivos pequenos (500 eventos).
    # Eventos que só existem no arquivo grande (jets.AOD.120.root) não têm rótulo confiável.
    # in_small = o evento aparece em pelo menos um arquivo pequeno.
    n_per_file = df.groupby("source_file").size()
    small_files = set(n_per_file[n_per_file <= SMALL_MAX].index)
    in_small = set(df.loc[df.source_file.isin(small_files), "eventNumber"])

    # Duplicatas (120 x pequenos) são idênticas (verificado: n_clusters e e_mean 100% iguais);
    # fica a cópia do arquivo pequeno, por consistência.
    n_raw = len(df)
    df["_big"] = ~df.source_file.isin(small_files)
    df = df.sort_values(["eventNumber", "_big", "source_file"], kind="mergesort")
    dup = df.duplicated("eventNumber", keep="first")
    df = df[~dup].drop(columns="_big").reset_index(drop=True)
    df["in_small"] = df.eventNumber.isin(in_small)
    print(f"eventos só no arquivo grande (sem cobertura do log): {int((~df.in_small).sum())}")

    sem = (df.n_clusters == 0).mean()
    um = (df.n_clusters == 1).mean()
    print(f"\nlinhas lidas: {n_raw} | duplicatas removidas: {int(dup.sum())} | eventos únicos: {len(df)}")
    print(f"eventNumber: {df.eventNumber.min()}-{df.eventNumber.max()}")
    print(f"eventos sem cluster: {sem:.3%} | com 1 cluster: {um:.3%}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.out.endswith(".csv"):
        df.to_csv(args.out, index=False)
    else:
        df.to_parquet(args.out, index=False)
    print(f"salvo em {args.out}")


if __name__ == "__main__":
    main()
