# Modalidades de configuração: referência, conservadora e exploratória

Cada cenário (`ordinal`, `nominal`, `misto`) traz três arquivos de parâmetros:

| Arquivo | Modalidade |
|---|---|
| `param_01_referencia.py` | **Referência** |
| `param_02_conservadora.py` | **Conservadora** |
| `param_03_exploratoria.py` | **Exploratória** |

Os **valores do bloco `mpg` são os mesmos nos três cenários**; mudam apenas as estratégias e as chaves específicas de cada cenário (`kmeans_smote_threshold` no ordinal; `vdm_q` no nominal e no misto; `peso_nominal` só no misto). O significado de cada parâmetro está em `docs/PARAMETROS.md`.

> **Sobre a origem dos valores.** O projeto não traz uma justificativa escrita para os números de cada modalidade. Os propósitos abaixo são uma **interpretação a partir dos valores e dos nomes dos arquivos**; trate-os como hipóteses de trabalho, não como definições do projeto.

## 1. Propósito de cada modalidade

**Referência — ponto de partida.** Valores intermediários, usados como base de comparação. É a configuração com que se roda o piloto e a que as demais modificam. Gera uma quantidade moderada de sintéticos (`rho = 0,8`) e usa critérios de seleção e de aceitação medianos.

**Conservadora — intervir menos e com mais cuidado.** Seleciona poucas sementes (limites `gamma_V`/`gamma_A` menores, `alpha = 0,4`, `peso_verde = 3`), gera menos sintéticos (`rho = 0,6`), proíbe duplicar observações originais e agrupa a maioria com mais rigor (mais reinícios e iterações, `K = 8`). Serve para avaliar o quanto se ganha com uma reamostragem restrita e com baixo risco de ruído, e como contraste "mínimo" da referência.

**Exploratória — intervir mais e com mais liberdade.** Aceita mais sementes (limites e `alpha` maiores), gera mais sintéticos (`rho = 0,9`), permite repetir combinações já existentes (`Sobreposicao = 1`) e usa mais clusters (`K = 12`). Serve para sondar o limite superior de intervenção e verificar se mais sintéticos e sementes mais próximas da maioria ajudam ou prejudicam.

## 2. Comparação dos valores

| Parâmetro | Significado | Referência | Conservadora | Exploratória | Leitura |
|---|---|:-:|:-:|:-:|---|
| `K` | Clusters da maioria | 10 | 8 | 12 | 8 = perfis mais amplos; 12 = mais específicos |
| `kmeans_n_init` | Reinícios do agrupamento | 10 | 15 | 10 | conservadora faz mais reinícios (mais estável) |
| `kmeans_max_iter` | Iterações por reinício | 300 | 400 | 300 | conservadora permite convergir por mais tempo |
| `gamma_V` | Limite Verde | 0.4 | 0.35 | 0.45 | menor = menos Verdes; maior = mais Verdes |
| `gamma_A` | Limite Amarelo | 0.6 | 0.55 | 0.65 | menor = mais Vermelhos descartados |
| `alpha` | Fração de Amarelos no pool | 0.6 | 0.4 | 0.7 | menor = pool menor |
| `peso_verde` | Peso das sementes Verdes | 2 | 3 | 2 | maior = favorece Verdes |
| `peso_amarelo` | Peso das sementes Amarelas | 1 | 1 | 1 | igual nas três |
| `k_neighbors` | Vizinhos elegíveis | 5 | 5 | 5 | igual nas três |
| `rho` | Fração da diferença a preencher | 0.8 | 0.6 | 0.9 | menor = menos sintéticos |
| `beta` | Orçamento de tentativas | 30 | 40 | 40 | referência tem o menor orçamento |
| `Sobreposicao` | Aceita duplicar originais (1) ou não (0) | 0 | 0 | 1 | só a exploratória aceita |
| `percentil_p` | Percentil do limiar τ (PCF) | 75 | 80 | 70 | maior = filtro mais permissivo |
| `tau_min` | Piso do limiar τ (PCF) | 0.5 | 0.55 | 0.45 | maior = filtro mais permissivo |

## 3. Onde cada modalidade é mais seletiva ou mais permissiva

| Etapa | Parâmetros | Conservadora | Exploratória |
|---|---|---|---|
| Escolha das sementes | `gamma_V`, `gamma_A`, `alpha`, `peso_verde` | **mais seletiva** | **mais permissiva** |
| Quantidade gerada | `rho` | **menos** sintéticos | **mais** sintéticos |
| Duplicar originais | `Sobreposicao` | proibido (igual à referência) | **permitido** |
| Filtro PCF | `percentil_p`, `tau_min` | **mais permissivo** (τ maior) | **mais rígido** (τ menor) |
| Agrupamento | `K`, `kmeans_n_init`, `kmeans_max_iter` | mais rigoroso, clusters mais amplos | clusters mais específicos |

**Ponto de atenção — as direções não são todas iguais.** A modalidade conservadora é mais seletiva na escolha das sementes e na quantidade, mas **mais permissiva no filtro PCF** (percentil 80 e `tau_min` 0,55 elevam o limiar τ, aceitando candidatos mais parecidos com a maioria). A exploratória é o oposto: permissiva nas sementes e rígida no PCF (percentil 70, `tau_min` 0,45). Isso pode ser intencional (o filtro compensando a seleção), mas o projeto não registra a razão. Na prática, cada modalidade é um **pacote** de mudanças, e não uma escala única de "mais" ou "menos" cuidado.

**Consequência metodológica.** As três variam vários parâmetros ao mesmo tempo; portanto, **diferenças de desempenho entre elas não podem ser atribuídas a um parâmetro específico**. Para isolar o efeito de um parâmetro, crie uma nova configuração copiando a referência e alterando **apenas um** valor (ver seção 6).

## 4. Medições na base SEER (fold 1 de 10, semente 43)

Contagens da etapa de reamostragem do MPG com as configurações reais, sobre o treino do fold 1 (43.742 exemplos: 37.890 majoritários e 5.852 minoritários; diferença de 32.038). *Taxa de aceitação* = sintéticos aceitos ÷ tentativas.

| Cenário | Modalidade | Verde | Amarelo | Vermelho | Pool | Sintéticos | Taxa de aceitação | Tempo (s) |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Ordinal | Referencia | 723 | 4.638 | 491 | 3.506 | 25.630 | 53% | 0.8 |
| Ordinal | Conservadora | 211 | 4.668 | 973 | 2.078 | 19.222 | 59% | 1.0 |
| Ordinal | Exploratoria | 1.782 | 3.954 | 116 | 4.550 | 28.834 | 87% | 0.9 |
| Nominal | Referencia | 954 | 4.777 | 121 | 3.820 | 25.630 | 63% | 1.2 |
| Nominal | Conservadora | 296 | 4.916 | 640 | 2.262 | 19.222 | 74% | 1.3 |
| Nominal | Exploratoria | 1.679 | 4.165 | 8 | 4.595 | 28.834 | 76% | 1.4 |
| Misto | Referencia | 1.075 | 4.762 | 15 | 3.932 | 25.630 | 65% | 4.8 |
| Misto | Conservadora | 379 | 5.148 | 325 | 2.438 | 19.222 | 75% | 5.9 |
| Misto | Exploratoria | 2.248 | 3.604 | 0 | 4.771 | 28.834 | 82% | 7.1 |

O que essas contagens mostram:

- **Seletividade na escolha das sementes.** A conservadora descarta muito mais exemplos como Vermelhos e mantém poucos Verdes; a exploratória quase não tem Vermelhos. Efeito: pool entre ~2.100 e ~2.400 sementes (conservadora), ~3.500 a ~3.900 (referência) e ~4.550 a ~4.800 (exploratória).
- **Quantidade.** Os sintéticos seguem `rho × diferença`: 19.222 (0,6), 25.630 (0,8) e 28.834 (0,9).
- **Taxa de aceitação.** Fica entre ~77% e ~87% na exploratória (que tem o filtro de duplicatas desligado, `Sobreposicao = 1`), entre ~53% e ~65% na referência e entre ~59% e ~76% na conservadora.
- **Custo.** A reamostragem leva de ~1 s (ordinal e nominal) a ~5–7 s (misto, que tem o agrupamento K-Prototypes) por fold.

Estas medições descrevem apenas a **etapa de geração** em um único fold. Elas **não** informam o desempenho dos classificadores (Recall, F1, AUC...), que só é obtido executando os experimentos.

### Sensibilidade ao `peso_nominal` (misto, referência, fold 1)

| `peso_nominal` | Verde | Amarelo | Vermelho | Pool |
|--:|--:|--:|--:|--:|
| 0.25 | 1.076 | 4.756 | 20 | 3.930 |
| 1 | 1.075 | 4.762 | 15 | 3.932 |
| 4 | 1.227 | 4.612 | 13 | 3.994 |

Neste fold, mudar o peso do bloco nominal de 0,25 para 4 alterou pouco a divisão em cores (de 1.076 para 1.227 Verdes); o efeito deve ser maior em bases em que os atributos nominais discriminem mais a classe.

## 5. Quando usar cada modalidade

| Objetivo | Modalidade sugerida |
|---|---|
| Primeira execução, teste rápido, conferência do ambiente (`experimentos_piloto.txt`) | Referência |
| Avaliar se uma reamostragem restrita já traz ganho, ou se os sintéticos estão introduzindo ruído | Conservadora |
| Verificar se mais sintéticos e sementes mais permissivas melhoram a métrica de interesse ou a pioram | Exploratória |
| Relato final comparável entre cenários | Referência, com as demais como análise de sensibilidade |

Recomendações práticas:

1. Rode as três modalidades com o **mesmo `random_state`** e o **mesmo `n_splits`**, para que usem as mesmas partições.
2. Compare as modalidades com a mesma métrica principal (por exemplo `PR_AUC_media`, `Recall_media`) e olhe também `_dp` e `_best`.
3. Observe o par Recall/Precision: mais sintéticos tendem a elevar o recall e reduzir a precisão.

## 6. Como criar uma nova modalidade ou isolar um parâmetro

1. Copie `parametros/<cenario>/param_01_referencia.py` para, por exemplo, `param_04_gamma_alto.py`.
2. Troque `id_configuracao` (deve terminar com o nome do cenário, ex.: `param_04_gamma_alto_ordinal`) e altere **somente** o parâmetro de interesse.
3. Adicione o novo arquivo a uma lista em `listas/<cenario>/` (um caminho por linha).
4. Execute `python run_MPG.py listas/<cenario>/<sua_lista>.txt` e compare com a referência.
