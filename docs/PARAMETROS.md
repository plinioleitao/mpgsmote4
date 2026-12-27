# Parâmetros dos arquivos de configuração

Cada arquivo em `parametros/<cenario>/param_XX_<modalidade>.py` define um dicionário `CONFIG`. Este documento explica **cada chave**, onde ela atua e o que acontece com valores **maiores** e **menores**. A comparação entre as modalidades referência, conservadora e exploratória está em `docs/MODALIDADES_REFERENCIA_CONSERVADORA_EXPLORATORIA.md`.

> **Como ler os efeitos.** "Tende a" indica um efeito esperado pela construção do algoritmo, não um resultado garantido: o desempenho final depende da base, do classificador e da interação entre parâmetros. Onde houve medição na base SEER (fold 1 de 10, semente 43), o número aparece no texto.

## 1. Estrutura do `CONFIG`

```python
CONFIG = {
    "id_configuracao": "param_01_referencia_ordinal",   # nome da execução
    "scenarios": ["ordinal"],                            # ordinal | nominal | misto
    "strategies": {"ordinal": ["original", "smote", ...]},
    "classifiers": ["LR", "SGD", "KNN", "SVM", "DT", "RF", "ET", "XGB", "CAT"],
    "mpg": { ... },                                      # parâmetros do MPG e dos baselines
    "validation": {"n_splits": 10, "shuffle": True},
    "random_state": 42,
}
```

### Onde cada parâmetro do bloco `mpg` atua

| Parâmetro | Ordinal | Nominal | Misto | Observação |
|---|:-:|:-:|:-:|---|
| `Sobreposicao`, `K`, `kmeans_n_init`, `kmeans_max_iter`, `gamma_V`, `gamma_A`, `alpha`, `peso_verde`, `peso_amarelo`, `k_neighbors`, `rho`, `beta`, `percentil_p`, `tau_min` | sim | sim | sim | só nas estratégias `mpg_*` |
| `vdm_q` | — | sim | sim | atributos nominais |
| `peso_nominal` | — | sem efeito | sim | só quando há numéricos/ordinais e nominais juntos |
| `kmeans_smote_threshold` | sim | — | — | só no baseline `kmeans_smote` |
| `baselines_igualar_mpg` | sim | sim | sim | só nas estratégias da biblioteca |
| `K` | sim | sim | sim | também define os clusters do baseline `kmeans_smote` |

## 2. Chaves de nível superior

### `id_configuracao`
Nome da execução. Compõe o nome da pasta em `resultados/` (`<id>_<data_hora>`). Deve **terminar com o nome do cenário** (`..._ordinal`, `..._nominal`, `..._misto`); um teste automático verifica isso. Não afeta os cálculos.

### `scenarios`
Lista com `"ordinal"`, `"nominal"` e/ou `"misto"`. Define como os atributos são tratados:

- **ordinal:** *todos* os atributos são ordinais (níveis ordenados). Não consulta `dados/metadados.csv`.
- **nominal:** *todos* os atributos são nominais (categorias sem ordem), com distância VDM. Não consulta `dados/metadados.csv`.
- **misto:** cada atributo é ordinal, nominal ou numérico conforme `dados/metadados.csv` (único cenário que usa o arquivo).

### `strategies`
Dicionário `cenário -> lista de estratégias`. Estratégias válidas por cenário:

| Estratégia | Cenário | O que faz |
|---|---|---|
| `original` | todos | Sem reamostragem (linha de base). |
| `smote` | ordinal | SMOTE da biblioteca sobre os dados padronizados; balanceia 1:1 por padrão. |
| `borderline_smote` | ordinal | Borderline-SMOTE: gera sintéticos perto da fronteira entre as classes. |
| `kmeans_smote` | ordinal | KMeans-SMOTE: agrupa os dados e gera sintéticos nos clusters ricos em minoritária. |
| `mpg_smote` | ordinal | MPG com interpolação e arredondamento; agrupamento K-Means no espaço padronizado. |
| `smoten` | nominal | SMOTEN da biblioteca (categorias; usa a moda entre vizinhos). |
| `mpg_smoten` | nominal | MPG com K-Modes (VDM), vizinhos por VDM e sorteio semente/vizinho por atributo. |
| `smotenc` | misto | SMOTENC da biblioteca (nominais pela moda, numéricos interpolados). |
| `mpg_smotenc` | misto | MPG com K-Prototypes (VDM nos nominais), vizinhos por min-max + VDM; ordinais ajustados ao nível observado mais próximo. |

Uma estratégia fora da lista do cenário gera erro de validação. Listas menores executam mais rápido; todas as estratégias de um mesmo cenário usam exatamente as mesmas partições (folds).

### `classifiers`
Qualquer subconjunto de `LR, SGD, KNN, SVM, DT, RF, ET, XGB, CAT`. Os hiperparâmetros de cada modelo são **fixos no código** (`mpg/classifiers.py`), não configuráveis aqui: LR (`max_iter=3000`, classes balanceadas), SGD (hinge), KNN (k=5; Euclidiana no ordinal, VDM + Manhattan nos nominais), SVM (LinearSVC), DT, RF e ET (300 árvores), XGB (250 árvores, profundidade 5, taxa 0,05), CAT (250 iterações, profundidade 6, taxa 0,05). Mais classificadores multiplicam o tempo total, pois cada um é treinado em todos os folds; a reamostragem, porém, é feita uma única vez por estratégia e fold.

### `validation`
- **`n_splits`** (inteiro ≥ 2; não pode exceder o número de exemplos da classe minoritária). Número de folds da validação cruzada estratificada externa. *Maior:* mais dados de treino por fold (modelos mais próximos do treinado com a base toda) e mais amostras para média e desvio, porém tempo proporcional ao número de folds. Atenção: o `_best` (melhor fold) tende a crescer com mais folds, pois é o máximo de mais valores; compare `_best` apenas entre execuções com o mesmo `n_splits`. *Menor:* mais rápido, mas médias mais ruidosas e treino menor por fold.
- **`shuffle`** (`True`/`False`, padrão `True`). Se os dados são embaralhados antes de dividir em folds. Com `False`, a divisão segue a ordem do arquivo e `random_state` não é usado na divisão. Mantenha `True`, salvo motivo específico (por exemplo, dados ordenados no tempo).

### `random_state`
Semente-base. Define as partições dos folds e, somada ao número do fold, as sementes da reamostragem e dos classificadores. Mesmo valor => mesmos folds e sorteios (reprodutível). Mudar o valor muda partições, amostra de amarelos, inicialização do agrupamento e sorteios; use valores diferentes para medir a variabilidade entre repetições, e o mesmo valor para comparar métodos de forma pareada.

## 3. Fluxo do MPG e parâmetros de cada etapa

```
treino do fold
  1. Agrupar a maioria em K clusters ............ K, kmeans_n_init, kmeans_max_iter (+ vdm_q, peso_nominal)
  2. Perfil de cada cluster (frequência dos valores)
  3. Pontuar cada minoritário e colorir ......... gamma_V, gamma_A
  4. Montar o pool de sementes .................. alpha, peso_verde, peso_amarelo
  5. Gerar candidatos .......................... k_neighbors, rho, beta (+ vdm_q)
  6. Filtrar candidatos ........................ Sobreposicao, percentil_p, tau_min
```

**Escore de similaridade.** Para um exemplo e um cluster da maioria, o escore é a *média, entre os atributos, da frequência relativa do valor do exemplo naquele atributo dentro do cluster* (varia de 0 a 1). Escore alto = o exemplo é típico da maioria; escore baixo = é incomum nela.

## 4. Parâmetros do bloco `mpg`

### Etapa 1 — Agrupamento da maioria

#### `K`
- **O que é:** número de clusters da classe majoritária (limitado ao tamanho da maioria). Cada cluster gera um perfil e um limiar τ próprio.
- **Como agrupa:** ordinal = K-Means no espaço padronizado; nominal = K-Modes com dissimilaridade VDM; misto = K-Prototypes. No baseline `kmeans_smote`, `K` é o número de clusters do KMeans.
- **Valor maior:** perfis mais específicos (subgrupos menores) e limiares τ mais locais; clusters pequenos geram frequências instáveis (poucos exemplos); mais custo de agrupamento. No `kmeans_smote`, clusters menores têm menos chance de atingir o limiar de proporção minoritária.
- **Valor menor:** perfis mais genéricos, que misturam subpopulações da maioria; clusters mais estáveis e mais rápido. A noção de "típico da maioria" fica mais grosseira.
- **Observação:** o efeito sobre as cores Verde/Amarelo/Vermelho depende dos dados; não há direção universal.

#### `kmeans_n_init`
- **O que é:** número de reinícios do agrupamento; vale o de menor custo. (O nome é histórico: vale também para K-Modes-VDM e K-Prototypes.)
- **Valor maior:** maior chance de um agrupamento melhor e menos dependência da inicialização; tempo do agrupamento cresce linearmente.
- **Valor menor:** mais rápido, mas o resultado varia mais conforme a semente.

#### `kmeans_max_iter`
- **O que é:** máximo de iterações por reinício.
- **Valor maior:** permite convergência completa; só tem efeito se o algoritmo ainda não convergiu antes do limite (o que costuma ocorrer cedo).
- **Valor menor:** pode interromper antes da convergência, deixando clusters menos refinados.

### Etapa 2–3 — Pontuação e cores dos minoritários

Cada exemplo minoritário é associado ao cluster majoritário mais próximo e recebe o escore de similaridade com o perfil desse cluster. Depois:

| Condição | Cor | Significado |
|---|---|---|
| escore < `gamma_V` | Verde | incomum na maioria: região "segura" da minoritária; semente prioritária |
| `gamma_V` ≤ escore < `gamma_A` | Amarelo | intermediário; entra no pool só parcialmente (`alpha`) |
| escore ≥ `gamma_A` | Vermelho | muito parecido com a maioria (sobreposição); **nunca** é semente |

#### `gamma_V`
- **Restrição:** `gamma_V` ≤ `gamma_A`.
- **Valor maior:** mais exemplos Verdes (e menos Amarelos); mais sementes prioritárias, mas também mais exemplos que já são parecidos com a maioria passam a ser tratados como "seguros".
- **Valor menor:** poucos Verdes; o pool depende mais dos Amarelos.

#### `gamma_A`
- **Valor maior:** menos Vermelhos; mais exemplos próximos da maioria viram sementes (Amarelos), aumentando o risco de gerar sintéticos na região majoritária (parcialmente contido pelo filtro PCF).
- **Valor menor:** mais Vermelhos descartados; pool menor e mais "limpo". Se for baixo demais, o pool pode ficar com menos de 2 sementes e o programa para com a mensagem *"Pool MPG com menos de duas sementes"*.
- **Medição (cenário ordinal, fold 1):** com 0,40/0,60 houve 723 Verdes, 4.638 Amarelos e 491 Vermelhos; com 0,35/0,55, 211/4.668/973; com 0,45/0,65, 1.782/3.954/116.

### Etapa 4 — Pool de sementes

O **pool** é formado por todos os Verdes mais uma fração `alpha` dos Amarelos.

#### `alpha`
- **Faixa:** 0 a 1.
- **Valor maior:** pool maior e mais diverso, com mais exemplos intermediários.
- **Valor menor:** pool menor e mais conservador. Com `alpha = 0`, só os Verdes entram. Pools pequenos repetem sementes com frequência e tendem a produzir sintéticos menos diversos.

#### `peso_verde` e `peso_amarelo`
- **O que são:** pesos relativos (não negativos, soma > 0) usados para sortear a semente de cada candidato: probabilidade da semente = seu peso ÷ soma dos pesos do pool.
- **Atenção:** o peso é **por semente**, não por cor. A fatia de sorteios que cabe aos Verdes é `nV·peso_verde / (nV·peso_verde + nA·peso_amarelo)`. Com muito mais Amarelos que Verdes no pool, os Amarelos ainda podem dominar mesmo com `peso_verde` maior.
- **Razão `peso_verde / peso_amarelo` maior:** mais sintéticos originados de Verdes.
- **Razão = 1:** sorteio uniforme sobre o pool.
- **`peso_amarelo = 0`:** Amarelos nunca são sementes, mas continuam no pool e ainda podem ser escolhidos como *vizinhos*.

### Etapa 5 — Geração dos candidatos

Para cada candidato: sorteia-se uma semente (pelos pesos), um vizinho dentro do pool (sorteio uniforme entre os `k_neighbors` mais próximos) e combinam-se os dois conforme o cenário (interpolação, sorteio por atributo ou ambos, no misto).

#### `k_neighbors`
- **O que é:** quantos vizinhos mais próximos da semente (dentro do pool) são elegíveis. A própria semente é excluída.
- **Valor maior:** vizinhos mais distantes; sintéticos mais diversos, porém menos locais (maior risco de cair fora da região da classe).
- **Valor menor:** sintéticos mais próximos das sementes e menos diversos; com 1, a semente sempre se combina com o mesmo vizinho, e aumentam as repetições.
- **Não vale para os baselines:** `smote`, `smoten`, `borderline_smote`, `kmeans_smote` e `smotenc` usam k fixo em 5 (limitado ao tamanho da minoritária).

#### `rho`
- **O que é:** fração da diferença entre as classes a ser preenchida. Meta de sintéticos = `floor(rho × (n_maioria − n_minoria))`.
- **Valor 1:** equilibra 1:1. **Valor 0:** não gera nada. **Acima de 1:** inverte o desbalanceamento (permitido, mas raramente desejável).
- **Valor maior:** mais sintéticos, mais tempo e maior peso dos sintéticos no treino do classificador (tende a elevar o recall e a reduzir a precisão).
- **Valor menor:** intervenção mais leve.
- **Medição (fold 1, diferença de 32.038):** `rho` 0,6 / 0,8 / 0,9 => 19.222 / 25.630 / 28.834 sintéticos.

#### `beta`
- **O que é:** orçamento de tentativas = `beta × meta` (dobrado quando `Sobreposicao = 0`). A geração para assim que atinge a meta.
- **Valor maior:** garante mais chances de atingir a meta quando muitos candidatos são rejeitados; só custa tempo se for necessário.
- **Valor menor:** a geração pode parar antes da meta e o programa emite o aviso *"MPG gerou X de Y sintéticos"*.
- **Medição:** nos testes, a taxa de aceitação ficou entre ~53% e ~87%, ou seja, foram necessárias só ~1,1× a ~1,9× a meta em tentativas. Valores como 30 ou 40 são muito folgados; só reduza se quiser limitar o pior caso.

### Etapa 6 — Filtros dos candidatos

#### `Sobreposicao`
- **0:** rejeita candidatos **idênticos a alguma observação original do treino** (de qualquer classe). O orçamento de tentativas é dobrado.
- **1:** aceita-os. Na prática, isso permite replicar combinações já existentes (efeito semelhante a oversampling por duplicação).
- **Observação:** o filtro não compara com sintéticos já aceitos; duplicatas entre sintéticos são permitidas. Com atributos de poucos níveis (no SEER, de 2 a 16 valores), combinações repetidas são comuns.

#### `percentil_p` e `tau_min` (filtro PCF)
- **Como funcionam:** para cada cluster majoritário c, calcula-se o escore de todos os seus membros em relação ao próprio perfil e define-se `τ_c = max(percentil_p dos escores, tau_min)`. Um candidato sintético é associado ao cluster mais próximo e é **aceito se seu escore for menor que τ_c**, isto é, se for *menos típico da maioria* do que o percentil `p` dos membros reais.
- **`percentil_p` (0 a 100) maior:** τ maior => filtro **mais permissivo** (aceita candidatos mais parecidos com a maioria; mais sintéticos aceitos; maior risco de invadir a região majoritária).
- **`percentil_p` menor:** filtro **mais rígido** (rejeita mais; a taxa de aceitação cai e pode ser necessário aumentar `beta`).
- **`tau_min`:** piso para τ. *Maior:* torna o filtro mais permissivo e, se for maior que todos os percentis, passa a definir sozinho o critério (`percentil_p` deixa de ter efeito). *Menor:* só importa quando o percentil de algum cluster é baixo.
- **Escala:** escores variam de 0 a 1. Um `tau_min` acima de 1 aceita qualquer candidato (desativa o filtro na prática), recurso usado nos testes automáticos.

### Distância nos atributos nominais

#### `vdm_q`
- **O que é:** expoente do VDM, `VDM_q(a, b) = Σ_c |P(c|a) − P(c|b)|^q`, estimado só no treino do fold e normalizado em [0, 1]. Com duas classes, equivale a `|P(1|a) − P(1|b)|^q`.
- **`q = 1`:** diferença linear entre as probabilidades de classe; busca de vizinhos por Manhattan.
- **`q = 2`:** diferenças pequenas ficam quase irrelevantes e diferenças grandes dominam (diferença de 0,2 vale 0,2 com `q=1` e 0,04 com `q=2`); busca por Euclidiana.
- **Onde atua:** agrupamento, atribuição de cluster e busca de vizinhos do MPG nos cenários nominal e misto. O KNN classificador usa sempre `q = 1` (não configurável).

#### `peso_nominal` (somente cenário misto)
- **O que é:** fator aplicado ao bloco nominal (VDM, em [0, 1] por atributo) na dissimilaridade do K-Prototypes. A dissimilaridade é `Σ(diferença padronizada)² nos numéricos/ordinais + peso_nominal × Σ VDM nos nominais`.
- **Padrão:** 1,0. Deve ser maior que zero.
- **Valor maior:** clusters formados mais pelos atributos nominais.
- **Valor menor:** clusters formados mais pelos numéricos/ordinais (cuja contribuição não tem teto).
- **Sem efeito** nos cenários ordinal e nominal, na busca de vizinhos e no KNN.
- **Medição (misto, referência, fold 1):** com `peso_nominal` 0,25 / 1,0 / 4,0 houve 1.076 / 1.075 / 1.227 Verdes, 4.756 / 4.762 / 4.612 Amarelos e 20 / 15 / 13 Vermelhos. Ou seja, nesta base e neste fold o efeito foi modesto.

### Baselines da biblioteca

#### `kmeans_smote_threshold` (cenário ordinal; faixa (0, 1])
- **O que é:** proporção mínima de exemplos da classe minoritária que um cluster precisa ter para ser usado pelo KMeans-SMOTE (`cluster_balance_threshold` da biblioteca). O KMeans é aplicado a todos os dados, com `K` clusters.
- **Valor maior:** só clusters muito ricos em minoritária são usados; geração concentrada nesses clusters. Se nenhum cluster passar, o programa para com a mensagem *"KMeans-SMOTE não encontrou clusters com amostras suficientes"*.
- **Valor menor:** quase todos os clusters ficam elegíveis (comportamento próximo ao do SMOTE comum). O padrão `0,1` foi escolhido por funcionar na base SEER; o modo automático da biblioteca falhou nela.

#### `baselines_igualar_mpg`
- **`False` (padrão):** os baselines da biblioteca balanceiam por completo (1:1), como `smote` e `smoten` do projeto original.
- **`True`:** geram o mesmo número de sintéticos que o MPG (`floor(rho × diferença)`), o que permite comparar os métodos com a mesma quantidade de dados sintéticos.

## 5. Parâmetros fixos no código (não configuráveis)

- k dos baselines da biblioteca = 5 (limitado ao tamanho da classe minoritária).
- Hiperparâmetros dos classificadores (seção `classifiers`).
- KNN classificador: VDM com `q = 1` nos nominais; min-max nos numéricos/ordinais (misto).
- Normalização do VDM em [0, 1] por atributo e peso 1 para o bloco numérico/ordinal no K-Prototypes.
- No cenário ordinal, a padronização (StandardScaler) é ajustada apenas no treino de cada fold.

## 6. Mensagens de diagnóstico mais comuns

| Mensagem | Causa provável | O que ajustar |
|---|---|---|
| `Pool MPG com menos de duas sementes` | `gamma_A` baixo, `gamma_V` baixo e `alpha` baixo | aumentar `gamma_A`, `gamma_V` ou `alpha` |
| `MPG gerou X de Y sintéticos após N tentativas` | filtros rígidos ou `beta` pequeno | aumentar `beta`, `percentil_p` ou `tau_min`; usar `Sobreposicao = 1` |
| `KMeans-SMOTE não encontrou clusters...` | `kmeans_smote_threshold` alto ou `K` grande | reduzir o limiar ou `K` |
| `A classe minoritária tem menos registros que n_splits.` | `n_splits` grande demais | reduzir `n_splits` |
| `peso_nominal deve ser maior que zero` | valor ≤ 0 | usar valor positivo |
