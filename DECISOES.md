# Decisões

Registro de toda mudança no protocolo congelado. Formato: data — quem — o quê — por quê.

- 27/11 — A — eventos sem cluster ficam NaN por evento; nas janelas entram só em frac_no_cluster
  e mean_n_clusters — evita zeros artificiais nas médias (diferente do notebook da Laura).
- 27/11 — A — eventos rotulados com eventNumber < 80000 são removidos do treino/validação (o script avisa).
- 27/11 — A — janelas não atravessam o corte treino/validação/teste; podem atravessar lacunas de
  eventNumber (blocos faltantes abaixo de 65500), pois a ordem é só por eventNumber.
- 27/11 — A — o log de perturbações só cobre os jobs dos arquivos pequenos (500 eventos). Os blocos que
  existem só no jets.AOD.120.root têm defeito (8–10% sem cluster) mas nenhum rótulo. Esses eventos
  são removidos de treino, validação e teste (estado desconhecido), como os blocos faltantes < 65500.
  Duplicatas 120 x pequenos são idênticas; fica a cópia do arquivo pequeno.
