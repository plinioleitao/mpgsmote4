# Projeto MPG — cenários ordinal, nominal e misto

Esta versão implementa três cenários experimentais separados para a base SEER:

- **Ordinal:** **todos** os atributos são tratados como ordinais (níveis ordenados). Comparam-se Original, SMOTE, Borderline-SMOTE, KMeans-SMOTE e MPG-SMOTE.
- **Nominal:** **todos** os atributos são tratados como nominais (categorias sem ordem), com distância **VDM**. Comparam-se Original, SMOTEN e MPG-SMOTEN.
- **Misto:** cada atributo é ordinal, nominal ou numérico, conforme `dados/metadados.csv`. Comparam-se Original, SMOTENC e MPG-SMOTENC. Os nominais usam **VDM**.

> **O arquivo `dados/metadados.csv` é usado somente no cenário misto.** Os cenários ordinal e nominal não o consultam: o primeiro assume que todos os atributos são ordinais; o segundo, que todos são nominais.

Esses cenários são hipóteses de representação para análise de sensibilidade; não afirmam que todas as variáveis tenham, por natureza, a mesma escala semântica. Consulte o codebook SEER antes de interpretar os resultados.

## 1. Estrutura

```text
projeto_mpg/
├── run_MPG.py
├── requirements.txt
├── README.md
├── parametros/{ordinal,nominal,misto}/
├── listas/{ordinal,nominal,misto}/
├── mpg/
│   ├── config.py
│   ├── data.py
│   ├── resampling.py
│   ├── vdm.py
│   ├── classifiers.py
│   ├── metrics.py
│   └── experiment.py
├── tests/
├── docs/
├── dados/
├── logs/
└── resultados/
```

## 2. Classificadores

A lista de nove modelos é LR, SGD, KNN, SVM (LinearSVC), DT, RF, ET, XGB e CAT. XGBoost e CatBoost são dependências necessárias para executar todos os nove; a execução falha com mensagem clara se uma dependência estiver ausente.

Nos cenários nominal e misto, o KNN usa **VDM** nos atributos nominais (`VDMEncoder` ajustado no treino do fold + distância de Manhattan; no misto, os numéricos/ordinais entram com min-max). Os demais classificadores recebem One-Hot Encoding. LR, SGD e LinearSVC também recebem padronização dos indicadores. CAT também recebe One-Hot nesta versão: não se trata de uma avaliação de seu tratamento categórico nativo.

## 3. Pré-processamento e controle de vazamento

A validação externa é StratifiedKFold. Em cada fold, a divisão entre treino e teste acontece antes de qualquer transformação aprendida ou reamostragem.

### Cenário ordinal

O `StandardScaler` é ajustado exclusivamente em `X_train` de cada fold. A transformação resultante é usada para `X_test` e para as etapas que dependem de geometria:

- K-Means do MPG usa coordenadas padronizadas;
- a busca de vizinhos do MPG usa distância Euclidiana no espaço padronizado;
- SMOTE recebe os dados padronizados.

No MPG, a geração/interpolação ordinal e a avaliação de perfis continuam na escala ordinal original; o scaler é usado para agrupamento e vizinhança. Depois, os dados originais e sintéticos são transformados para a escala padronizada antes do classificador. Isso evita arredondar valores na escala padronizada.

Todos os classificadores ordinais recebem as features padronizadas. Para árvores e ensembles, a transformação afim por atributo não é normalmente necessária, mas não altera a ordenação dos valores e mantém uma entrada comum dentro do cenário.

### Cenário nominal

Os códigos originais são preservados no K-Modes com VDM, SMOTEN, MPG-SMOTEN e KNN-VDM. Não se aplica StandardScaler aos códigos antes dessas operações, pois isso não é necessário e poderia obscurecer a interpretação categórica. Para os demais classificadores, o One-Hot Encoder é ajustado dentro do pipeline do fold; LR, SGD e LinearSVC recebem também StandardScaler sobre os indicadores.

**Em todos os cenários, a reamostragem ocorre exclusivamente no treinamento. O teste permanece na distribuição natural e nunca é reamostrado.**

## 4. Métricas

Sete métricas usam `predict()`: Recall, Precision, F1, Specificity, Accuracy, Balanced Accuracy e MCC. Três métricas usam escores contínuos orientados à classe positiva 1: ROC AUC, PR AUC (área trapezoidal sob a curva Precisão-Recall) e Average Precision. O programa usa `predict_proba()` quando disponível e, caso contrário, `decision_function()` (caso de LinearSVC e SGD hinge).

Average Precision não deve ser chamada automaticamente de PR AUC trapezoidal: são resumos relacionados, mas não idênticos. ROC AUC e AP são calculadas nos folds de teste originais.

### Resumo por métrica

Em `resultados_resumidos.csv`, cada métrica gera três colunas: `_media`, `_dp` (desvio padrão entre folds) e `_best` (melhor valor entre todos os folds; todas as métricas são "quanto maior, melhor"). Exemplo: `Recall_media`, `Recall_dp`, `Recall_best`. O detalhe de cada fold está em `resultados_por_fold.csv`.

## 5. Dados SEER e alvo

O alvo é 1 se metástase em fígado OU pulmão for `Yes`; é 0 quando não há `Yes` e ambas as colunas não são ausentes. Linhas com ausência em uma das duas colunas, sem evidência positiva na outra, são excluídas. As duas colunas que definem o alvo são removidas das features. Features ausentes ou não numéricas causam erro, em vez de imputação silenciosa.

**Atenção científica:** verificar no codebook como interpretar `Unknown`, `Blank(s)` e outros códigos especiais. A regra operacional do alvo precisa ser confirmada antes dos resultados finais; desconhecido não deve ser confundido automaticamente com ausência de metástase.

## 5.1 Distância VDM, cenário misto e baselines

- **VDM (Value Difference Metric):** toda distância entre atributos nominais é VDM, estimado só no treino do fold: `VDM_q(a, b) = Σ_c |P(c|a) − P(c|b)|^q` (`vdm_q` = 1 ou 2). Ele é usado (1) no agrupamento da maioria (K-Modes com dissimilaridade VDM no nominal; K-Prototypes no misto), (2) na atribuição de objetos e candidatos ao cluster, (3) na busca de vizinhos do MPG-SMOTEN/MPG-SMOTENC e (4) no KNN. **Não há Hamming nem casamento simples.**
- **MPG-SMOTENC (cenário misto):** atributo *numérico* → interpolação e arredondamento; *ordinal* → interpolação e ajuste ao nível observado mais próximo; *nominal* → sorteio entre semente e vizinho. A vizinhança combina min-max (numéricos/ordinais) e VDM (nominais); o agrupamento é K-Prototypes (média nos numéricos/ordinais; moda + VDM nos nominais). Os classificadores recebem StandardScaler nos numéricos/ordinais e One-Hot nos nominais.
- **Baselines da biblioteca (imbalanced-learn):** `borderline_smote` e `kmeans_smote` (cenário ordinal, sobre dados padronizados) e `smotenc` (cenário misto). Por padrão balanceiam por completo, como SMOTE/SMOTEN; com `"baselines_igualar_mpg": True` geram o mesmo número de sintéticos do MPG. O KMeans-SMOTE usa `K` clusters e `kmeans_smote_threshold`.
- **Formato do `dados/metadados.csv`:** colunas `atributo,tipo`; tipos `ordinal`, `nominal` ou `numerico`; o nome pode ser o original do SEER; separador vírgula ou ponto e vírgula.

## 6. Instalação e execução

Crie e ative o ambiente virtual e instale as dependências (Ubuntu):

```bash
sudo apt install python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Execute os testes:

```bash
pytest -q
```

Pilotos:

```bash
python run_MPG.py listas/ordinal/experimentos_piloto.txt
python run_MPG.py listas/nominal/experimentos_piloto.txt
python run_MPG.py listas/misto/experimentos_piloto.txt
```

Experimentos completos:

```bash
python run_MPG.py listas/ordinal/experimentos.txt
python run_MPG.py listas/nominal/experimentos.txt
python run_MPG.py listas/misto/experimentos.txt
```

Outro arquivo de metadados (cenário misto): `--metadados caminho/metadados.csv`.

O CSV pode ser colocado em `dados/seer.csv`; alternativamente, o carregador usa a URL definida em `mpg/data.py`. Para outro caminho, use `--dados caminho/arquivo.csv`.

Cada configuração gera uma pasta própria em `resultados/`, com resultados por fold, resumo, manifesto, log e cópia da configuração. Resultados anteriores não são sobrescritos.

## 7. Parâmetros e reprodutibilidade

Os parâmetros de referência, conservadores e exploratórios estão separados por cenário. A explicação de cada parâmetro (com o efeito de valores maiores e menores) está em `docs/PARAMETROS.md`, e a comparação entre as três modalidades e o propósito de cada uma em `docs/MODALIDADES_REFERENCIA_CONSERVADORA_EXPLORATORIA.md`. As três configurações variam diversos parâmetros simultaneamente; portanto, não permitem atribuir causalidade a uma única alteração. Para isso, seria necessário um estudo de ablação ou desenho experimental que alterasse um fator de cada vez.

A semente aleatória é registrada na configuração. Recomenda-se também arquivar versões do Python e bibliotecas, dados exatos utilizados, manifesto e logs de cada execução.

## 8. Limitações conhecidas

- A implementação do MPG foi mantida a partir do projeto fornecido. Antes de afirmar equivalência integral com uma publicação ou especificação externa, compare cada etapa e fórmula com a descrição original.
- O VDM depende de P(classe | valor) estimado no treino; categorias raras geram estimativas instáveis.
- O VDM mede semelhança entre categorias pela distribuição de classes, não por significado clínico das categorias.
- O CatBoost é avaliado após One-Hot Encoding nesta implementação, não com sua entrada categórica nativa.
- Os resultados de um único benchmark não garantem generalização para outras populações ou bases.
- Métricas de decisão e métricas baseadas em escore medem aspectos diferentes; não são intercambiáveis.

Consulte `docs/ALTERACOES_E_VALIDADE.md` para a descrição dos cuidados metodológicos e ameaças à validade.

### Otimizações computacionais recentes

A implementação reutiliza o conjunto reamostrado entre os classificadores de uma
mesma estratégia/fold e pré-calcula em lote as listas de vizinhos do pool do MPG.
Essas mudanças evitam reexecutar a reamostragem para cada classificador e evitam
consultas individuais repetidas ao `NearestNeighbors` durante a geração. Os
parâmetros metodológicos e os critérios de aceitação foram mantidos. Consulte
`docs/ALTERACOES_E_VALIDADE.md` para as ressalvas de equivalência e os testes.
