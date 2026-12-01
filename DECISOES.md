# Decisões

Registro de toda mudança no protocolo congelado. Formato: data — o quê — por quê.

- 27/11 — eventos sem cluster ficam NaN por evento; nas janelas entram só em frac_no_cluster
  e mean_n_clusters — evita zeros artificiais nas médias.
- 27/11 — eventos rotulados com eventNumber < 80000 são removidos do treino/validação (o script avisa).
- 27/11 — janelas não atravessam o corte treino/validação/teste; podem atravessar lacunas de
  eventNumber (blocos faltantes abaixo de 65500), pois a ordem é só por eventNumber.
- 27/11 — o log de perturbações só cobre os jobs dos arquivos pequenos (500 eventos). Os blocos que
  existem só no jets.AOD.120.root têm defeito (8–10% sem cluster) mas nenhum rótulo. Esses eventos
  são removidos de treino, validação e teste (estado desconhecido), como os blocos faltantes < 65500.
  Duplicatas 120 x pequenos são idênticas; fica a cópia do arquivo pequeno.
- 28/11 — ϵᵢ do ℒ_disp = média de `v_wstd` no treino (dispersão típica da variável), via
  `eps_disp_scale=1` em `src/losses.py` — com ϵ pequeno o denominador de eta e phi (média ≈ 0)
  cruza o zero e a razão explode. Fixado sem olhar o teste.
- 28/11 — no ℒ_calo, argumento de log fora do domínio físico (R̄ > 1 ou desvio < 0 na reconstrução)
  é cortado em ϵ_c / ϵ_s, e o denominador de q5 usa max(S_Rhad, 0) + ϵ_s — evita NaN; o corte zera
  o gradiente do ℒ_calo nesses casos, e o ℒ_rec continua puxando. Fixado sem olhar o teste.
- 28/11 — clamp de sⱼ e s_k em [−6, 6] feito como projeção após o passo do otimizador
  (`ObjectiveLoss.project_`), não dentro da perda.
- 28/11 — o modelo usa log nas 9 features `_wstd` antes do z-score (`model_space` e `fit_scaler` em
  `src/losses.py`; média e desvio no espaço log, só com `X_train`; o `scaler.json` continua sendo o da
  escala física e o contrato não muda) — `rhad_wstd` tem cauda pesada (mediana 0,51, máx. 13,3 nas
  janelas de treino, vinda de 143 de 51.312 eventos com cluster de treino + validação com
  |rhad| > 5), e com z-score direto um resíduo de 0,3σ levava o desvio reconstruído abaixo de 0 e
  fazia o ℒ_calo dominar (1,47 contra 0,045 do ℒ_rec). Todas as `_wstd` são > 0 no treino e na
  validação (mínimo 0,0067, weta2). Medido só em treino e validação.
- 28/11 — desvio reconstruído na escala física = exp(·) da saída no espaço log, sempre > 0. Com isso,
  o corte da entrada anterior sobre o ℒ_calo só atua em q1/q2 (R̄ > 1), como proteção contra NaN:
  no treino o máximo é 0,817 (reta) e 0,860 (rphi).
- 28/11 — ϵᵢ do ℒ_disp passa a ser a média geométrica de `v_wstd` no treino (exp da média no espaço
  log), que substitui a média aritmética da entrada anterior — é o que sai do scaler no espaço log.
- 28/11 — γ = 1 mantido: com o log, ruído de 0,3σ dá ℒ_calo = 0,0039 contra ℒ_rec = 0,045. Se a
  ablação com e sem ℒ_calo der igual, essa escala pequena é a primeira hipótese.
- 28/11 — a PCA (SPE/T²) usa a mesma transformação do autoencoder (`model_space` e `fit_scaler` de
  `src/losses.py`), para a comparação ser justa.
- 28/11 — hiperparâmetros do AE (`src/train.py`, DEFAULTS), fixados antes da primeira rodada completa
  e sem ajuste olhando o teste: MLP 20→32→8→32→20 (ReLU, latente e saída lineares), Adam, 300 épocas,
  lote 128, lr 1e-3 para a rede e 1e-3·10 = 1e-2 para sⱼ e s_k, CPU. Robbins–Monro nas últimas 10% das
  épocas (30), uma passada por época na validação normal em ordem aleatória, lote |B| = 1 (com
  η_τ = 0,01 fixo, |B| maior limitaria quanto τ consegue subir em 30 épocas), τ₀ = 0. A ablação do
  Robbins–Monro (quantil 0,99 offline dos escores finais de validação) usa o mesmo modelo de cada run.
- 28/11 — ablação "AE com MSE simples" = sⱼ fixo em 0 (σⱼ = 1), sem ℒ_disp e ℒ_calo; o escore é
  max|r_c|.
- 28/11 — MLflow em SQLite (`mlruns/mlflow.db`) em vez da pasta de arquivos: o MLflow 3.x recusa o
  backend de arquivos. Continua local e sem servidor.
- 28/11 — ablações do AE com 10 seeds (0–9) em vez de 3, todas reportadas, sem escolher as melhores.
  Motivo: com 3 seeds a variação entre seeds (MCC do completo 0,941 / 0,722 / 0,954) é maior que a
  diferença entre presets. Seed não é hiperparâmetro e não favorece nenhum preset; a decisão foi
  tomada depois de ver o teste das 3 primeiras seeds, por isso fica registrada aqui antes de rodar.
  A mesma seed dá a mesma inicialização e a mesma ordem de lotes em todos os presets, então a
  comparação entre presets é pareada por seed (Wilcoxon ou bootstrap pareado).
  Métrica principal da ablação: AUC-ROC (mede o escore sem depender de onde o limiar cai); MCC,
  falso alarme, detecção e latência vão junto. Nenhum critério de seleção ou descarte de seeds
  (inclusive pela ℒ_total de validação) é aplicado a estes resultados.
- 28/11 — cada run grava em config.yaml o commit do código (`git_commit`) e se `src/` tinha
  mudança não commitada (`git_dirty`).
- 29/11 — baselines estatísticos (`src/baselines.py`), fixados antes de rodar no teste:
  - feature única (`frac_no_cluster` para cima; `e_wmean`, `weta2_wmean`, `eratio_wmean` para baixo),
    na escala física, limiar = quantil 0,99 da validação;
  - CUSUM unilateral para baixo no `e_wmean`, sobre a sequência de janelas: x padronizado com média e
    desvio do treino, Sₜ = min(teto, max(0, Sₜ₋₁ − xₜ − k)), k = 0,125. O limiar h é o quantil 0,99 de
    S na validação calculado sem teto; no teste usa-se teto = 1,2h (sem teto a estatística não volta a
    zero depois de um período e o falso alarme explode). Escore para a AUC = Sₜ com teto.
- 29/11 — PCA com SPE e T², no mesmo espaço do AE (`model_space` + `fit_scaler` de `src/losses.py`):
  número de componentes = menor k com variância explicada acumulada ≥ 95% no treino; limiares no
  quantil 0,99 da validação para SPE e para T² separados; versão combinada (alarme se SPE ou T²)
  com cada limiar no quantil 0,995 da validação, para o falso alarme somado ficar perto de 1%.
- 29/11 — análise estatística das ablações (`src/ablation_stats.py`), definida antes de rodar:
  família principal de 3 comparações sequenciais na AUC-ROC (limiar não entra), pareadas por seed:
  ℒ_rec − MSE (variância aprendida), ℒ_rec+ℒ_disp − ℒ_rec (ℒ_disp), completo − ℒ_rec+ℒ_disp (ℒ_calo).
  Wilcoxon pareado bicaudal com correção de Holm nas 3; IC de 95% da diferença média por bootstrap
  pareado (10.000 reamostragens, semente 0). MCC, falso alarme e detecção são reportados como
  exploratórios, sem correção. AE × ocupação: fração de seeds em que o AE fica abaixo do baseline.
- 29/11 — CUSUM refeito por evento, depois de ver o teste. A versão pré-registrada acima (sobre a
  sequência de janelas) deu falso alarme de 56% no teste. A causa foi diagnosticada só com treino e
  validação: janelas vizinhas têm autocorrelação 0,90 e a média do `e_wmean` na validação fica 0,18σ
  abaixo da do treino, então com k = 0,125 S cresce sem parar já na validação (90% das janelas com
  S > 0, h = 83). O k = 0,125 foi pensado para eventos quase independentes, como no protótipo. Versão
  corrigida (`cusum_e_evento`): CUSUM na média por evento do e (padronizada com o treino), eventos
  sem cluster não atualizam S, h = quantil 0,99 da validação lido nas posições das janelas, teto 1,2h,
  escore = S no último evento de cada janela de teste. Os dois aparecem em results/baselines.csv;
  o texto usa a versão por evento e cita a por janela como armadilha.
- 29/11 — figura de monitoramento (`fig_monitoring`, Seção 2.3) e tabelas em results/: a figura usa
  o AE completo nas seeds 0 e 1, as duas primeiras pelo número, sem olhar o resultado delas no teste.
  As trajetórias dessas duas runs ficam em `results/monitoring_epochs.csv` (por época) e
  `results/monitoring_tau_trace.csv` (passos do Robbins–Monro, 1 a cada 10), para a figura ser refeita
  sem as runs. A contagem da feature do escore máximo nas janelas de teste com alarme (RM, 10 seeds
  somadas) fica em `results/argmax_features.csv`.
- 29/11 — observação, sem mudança: a projeção em [−6, 6] fica ativa no fim do treino. Em todas as 30
  runs com variância aprendida (rec, rec_disp, full), 8 dos 20 sⱼ terminam em −6 (σⱼ² ≈ 0,0025). O
  conjunto muda entre runs: `et_wmean` e `rhad_wstd` em 30 de 30, `mean_n_clusters` em 28, `e_wmean`
  em 24, `frac_no_cluster` em 5. No full, os 6 s_k terminam em −6 em 9 das 10 seeds (5 de 6
  na outra). O limite foi fixado antes das runs e não muda agora; o texto deve dizer que essas
  variâncias ficam no limite da projeção e que o peso dessas features no escore (Eq. 16) é definido
  pelo limite, não pelo ótimo σ² = MSE.
- 01/12 — comparação de representações (`src/representation_compare.py`), definida antes de rodar no
  teste. Pergunta: o ganho veio da agregação em janelas ou dos métodos? Mesmos métodos e protocolo
  nas três representações:
  - **evento:** 10 features por evento (média de cada uma das 9 variáveis sobre os clusters + n_clusters),
    z-score com o treino; eventos sem cluster ficam com as 9 médias na média do treino (z = 0) e
    n_clusters = 0 carrega a informação. Split de eventos idêntico ao do build_windows. Avaliação por
    evento: rótulo de estado, normal limpo (fora dos períodos e a mais de 100 eventos do fim), latência
    em eventos;
  - **escore agregado:** o escore por evento suavizado por média móvel causal de 100 eventos (o mesmo W),
    limiar no quantil 0,99 do escore suavizado da validação, avaliado por evento;
  - **janela:** as 20 features de janela, no espaço do AE (log nos desvios + z-score), como em baselines.py.
  - Métodos: PCA (k com 95% da variância do treino; T² e SPE) e ICA (FastICA do scikit-learn, mesmo k
    da PCA da representação, whiten "unit-variance", random_state 0; escore I² = soma dos quadrados das
    componentes independentes). Limiar: quantil 0,99 da validação. Sem point adjustment.
