# otim-tsad — Função objetivo com incerteza para detecção de defeitos em calorímetros

Um autoencoder treinado só com
dados normais, com perda de reconstrução com variância aprendida, consistência média–dispersão
e termo calorimétrico, e limiar ajustado por Robbins–Monro, aplicado a janelas de eventos
simulados com o Lorenzetti Showers. Cenário: células mortas (`deadcells`).

## Ambiente

    conda env create -f environment.yml && conda activate otim-tsad

(ou um ambiente com Python ≥ 3.9, numpy, pandas, scipy, scikit-learn, uproot ≥ 5, awkward ≥ 2, torch, mlflow ≥ 3 e pyyaml)

O MLflow é local, sem servidor, com backend SQLite em `mlruns/mlflow.db` (o MLflow 3.x recusa o
backend de arquivos). Para ver as runs: `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

## Dados

Os dados derivados já estão no repositório, em `data/deadcells/`:

| Arquivo | Conteúdo |
|---|---|
| `events.csv` | uma linha por evento: eventNumber, n_clusters, média das 9 variáveis de cluster (NaN sem cluster), in_small |
| `perturbed_events.npy` | eventNumbers marcados como perturbados no log da simulação |
| `windows.npz` | janelas (W=100, passo 10): `X_train`, `X_val`, `X_test` (20 features, escala física), `feature_names`, `y_state_test`, `clean_test`, `last_event_test`, `eventNumber_last_test` |
| `scaler.json` | média e desvio de cada feature no treino (z = (x − mean)/std) |
| `periods.json` | parâmetros, períodos de defeito (em eventos e em janelas) e máscara de normal limpo |

### Reproduzir do zero (~10 GB de AODs + 5 GB de log)

    bash reproduce_data.sh ~/AOD_deadcells

O script baixa os 132 AODs e o log do link público do CERNBox (retomando downloads interrompidos),
confere os arquivos, extrai as features, monta rótulos e janelas e roda os baselines de referência.
Passo a passo:

    bash scripts/download_aod.sh deadcells ~/AOD_deadcells
    python diag/checa_root.py ~/AOD_deadcells
    python scripts/extract_aod.py     --aod-dir ~/AOD_deadcells --out data/deadcells/events.csv
    python scripts/labels_from_log.py --log ~/AOD_deadcells/jets_wanomalies_deadcells.out --out data/deadcells/perturbed_events.npy
    python scripts/build_windows.py   --events data/deadcells/events.csv --labels data/deadcells/perturbed_events.npy --out data/deadcells
    python -m diag.sanity data/deadcells

Resultado esperado do último comando:

    frac_no_cluster  FA 0.005 | det 0.965 | períodos 4/4 | lat(ev) [97, 29, 9, 60] | MCC 0.956 | AUC 0.997
    e_wmean          FA 0.002 | det 0.734 | períodos 4/4 | lat(ev) [97, 99, 59, 50] | MCC 0.737 | AUC 0.968
    weta2_wmean      FA 0.007 | det 0.499 | períodos 4/4 | lat(ev) [157, 99, 59, 70] | MCC 0.540 | AUC 0.950
    eratio_wmean     FA 0.002 | det 0.275 | períodos 4/4 | lat(ev) [427, 159, 589, 110] | MCC 0.373 | AUC 0.874

## Protocolo

- Treino: eventNumber < 80000, só normais; validação: últimos 10% do treino; teste: eventNumber ≥ 80000.
- Duplicatas removidas; eventos que só existem no arquivo grande (`jets.AOD.120.root`) ficam fora,
  porque o log de perturbações não cobre esses blocos (ver `DECISOES.md`).
- Janelas de 100 eventos, passo 10, mínimo de 50 eventos com cluster; rótulo da janela = estado
  do último evento; períodos de defeito fundindo buracos < 300 eventos.
- Limiares só com dados normais (validação). Sem point adjustment.
- Métricas: falso alarme no normal limpo, detecção dentro dos períodos, latência por período,
  MCC e AUC-ROC (`src/evaluate.py`).

## Avaliar um método

Cada método salva em `runs/<nome>/` os arquivos `scores_test.npy`, `alarms_test.npy` e `config.yaml`. Depois:

    python -m src.evaluate --data data/deadcells --run runs/<nome>     # gera metrics.json

Ou em Python:

    from src.evaluate import load_split, evaluate
    d = load_split("data/deadcells")
    m = evaluate(scores, alarms, d["y_state"], d["clean"], d["periods"], step=d["step"])

## Treinar o autoencoder

    py -m src.train --preset full --seed 0     # presets: mse, rec, rec_disp, full -> runs/ae_<preset>_s<seed>/
    py -m src.summarize                         # média ± desvio por preset -> runs/summary.json; em results/:
                                                # ablation_seeds.csv, argmax_features.csv, monitoring_*.csv
    py tests/test_losses.py && py tests/test_train.py

(`python` no lugar de `py` fora do Windows.)

## Baselines, análise das ablações e figuras

    python -m src.baselines        # feature única, CUSUM e PCA (SPE/T²) -> runs/bl_*/ e results/baselines.csv
    python -m src.ablation_stats   # testes pareados por seed -> results/ablation_stats.csv, results/ae_vs_baselines.csv
    python -m src.figures          # figuras do artigo -> paper/figs/

## Estrutura

    scripts/   extract_aod.py, labels_from_log.py, build_windows.py, download_aod.sh
    src/       evaluate.py, losses.py, model.py, train.py, baselines.py, pca_spe.py
    diag/      verificações (checa_root.py, sanity.py, ...)
    data/      dados derivados por cenário
    configs/  runs/  paper/  slides/
    DECISOES.md   registro de toda mudança no protocolo

## Fonte dos dados

AODs simulados por Laura Boggia com o Lorenzetti Showers v2025.11 (link público no CERNBox,
pasta `anomaly/100k_events/AOD_deadcells`).
