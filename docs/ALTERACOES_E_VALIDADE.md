# Alterações implementadas e cuidados de validade

## Representações
- Ordinal: as features numéricas são padronizadas por fold. O `StandardScaler` é ajustado somente no subconjunto de treinamento e transforma treino e teste com os mesmos parâmetros.
- Nominal: os códigos categóricos são mantidos sem padronização nas rotinas K-Modes (com dissimilaridade VDM), SMOTEN e KNN (VDM). Nos demais classificadores, aplica-se One-Hot Encoding; LR, SGD e LinearSVC recebem também padronização dos indicadores.

## Reamostragem e vazamento
A separação externa em folds ocorre antes de qualquer ajuste de scaler ou reamostragem. SMOTE, SMOTEN e MPG recebem exclusivamente o treinamento do fold. O teste conserva a distribuição natural e não participa de imputação, padronização, codificação aprendida ou geração sintética.

## Classificadores
A lista foi reduzida a LR, SGD, KNN, LinearSVC, DT, RF, ET, XGB e CAT. O CAT recebe One-Hot Encoding nesta implementação; portanto, os resultados não devem ser descritos como avaliação de tratamento categórico nativo do CatBoost.

## Métricas
Sete métricas usam a classe prevista: Recall, Precision, F1, Specificity, Accuracy, Balanced Accuracy e MCC. ROC AUC e Average Precision usam escores contínuos orientados à classe positiva 1, obtidos por `predict_proba` quando disponível e, caso contrário, `decision_function`.

## Limitações que exigem auditoria antes do estudo definitivo
1. Confirmar a semântica dos valores `Unknown`, `Blank(s)` e ausentes no codebook SEER; a regra do alvo não deve converter automaticamente categorias desconhecidas em negativos.
2. Confirmar a adequação substantiva da interpretação ordinal de cada feature e a codificação categórica usada no cenário nominal.
3. Auditar, em amostras reais, o agrupamento K-Modes com VDM e a estabilidade do VDM para categorias raras.
4. O VDM mede semelhança entre categorias pela distribuição de classes estimada no treino; não representa similaridade semântica entre as categorias do SEER.
5. A implementação MPG preserva a lógica recebida, mas precisa ser comparada passo a passo com a especificação/artigo original antes de afirmar equivalência integral.
6. As três configurações de parâmetros alteram vários parâmetros simultaneamente; não permitem atribuir diferenças de resultado a um único parâmetro.
7. Reportar média e desvio-padrão entre folds, além da prevalência da classe positiva no teste. AP (Average Precision) não é idêntica à área trapezoidal convencional da curva Precision-Recall.
8. `class_weight="balanced"` é aplicado em LR, SGD, LinearSVC, DT, RF e ET; documentar essa diferença no desenho experimental.

## Verificações executadas nesta entrega
- `python -m compileall -q .`: concluído sem erros.
- `pytest -q`: 8 testes aprovados.
- Teste funcional de ajuste, previsão e extração de escore para os nove classificadores em ambos os cenários: aprovado no ambiente de construção.
- Execução reduzida de integração para Original/SMOTE no ordinal e Original/SMOTEN no nominal: aprovada.
- Teste do MPG ordinal com scaler: aprovado; o scaler foi usado para geometria e a função de geração retornou valores na escala original.
- Na revisão atual, a suíte `pytest` (34 testes) e execuções na base SEER real passam sem a dependência `kmodes`.
- A base SEER completa não foi executada nesta validação.

## Otimizações computacionais da reamostragem (revisão)

Foram implementadas duas otimizações sem alteração intencional dos parâmetros ou
critérios metodológicos:

1. **Reutilização da reamostragem:** em cada combinação de estratégia e fold, o
   pré-processamento e a chamada de `apply_strategy` são executados uma única vez.
   Os classificadores daquele experimento recebem exatamente os mesmos `X_res`
   e `y_res`. As partições da validação cruzada são materializadas uma vez e
   reutilizadas por todas as estratégias.
2. **Pré-computação dos vizinhos:** depois do ajuste de `NearestNeighbors` sobre
   o pool, os vizinhos de todos os elementos são consultados em lote. O laço de
   geração recupera a lista correspondente à semente sorteada, removendo o próprio
   índice como na implementação anterior. A métrica, o número de vizinhos, a
   distribuição de seleção das sementes e os critérios de aceitação permanecem
   inalterados.

Os testes automatizados verificam que a lista pré-computada coincide com a lista
obtida por consulta individual em um conjunto de teste sem empates ambíguos e que
a reamostragem é chamada uma vez por estratégia/fold, independentemente do número
de classificadores.

**Nota de validade:** a pré-computação em lote pode resolver empates de distância
na mesma ordem ou em ordem diferente da consulta individual, dependendo da versão
do scikit-learn e da estrutura dos dados. Portanto, para uma auditoria estrita de
reprodutibilidade, recomenda-se comparar os vizinhos e os exemplos sintéticos em
amostras reais representativas, com sementes fixas, antes de considerar os
resultados numéricos históricos diretamente intercambiáveis. A mudança de ordem
em empates pode alterar a sequência de candidatos, embora não altere a definição
da métrica ou o conjunto de vizinhos de menor distância em condições sem empate.

## Revisão: VDM, cenário misto, baselines e métricas

- **Atributos nominais:** o VDM, estimado apenas no treino do fold, é usado no agrupamento da maioria (K-Modes com VDM no nominal; K-Prototypes no misto), na atribuição de cluster, na busca de vizinhos e no KNN. Hamming e o K-Modes clássico foram removidos (dependência `kmodes` descartada).
- **Regras de tipo:** ordinal = todos ordinais; nominal = todos nominais; `dados/metadados.csv` só no misto. Testado: nos cenários ordinal e nominal o resultado não muda, mesmo com metadados contrários.
- **Baselines:** Borderline-SMOTE e KMeans-SMOTE (ordinal) e SMOTENC (misto), da biblioteca imbalanced-learn.
- **Métricas:** inclui `PR_AUC` (trapezoidal) além de `Average_Precision`; o resumo traz `_media`, `_dp` e `_best` (melhor fold) para cada métrica.
- **Desempenho:** a geração de sintéticos foi vetorizada (candidatos em lote, similaridade de perfis por valores distintos, vizinhos consultados uma vez). Na base SEER (fold de 90 %), a reamostragem do MPG ordinal caiu de ~44 s para ~0,7 s, com a mesma classificação Verde/Amarelo/Vermelho (723/4638/491), o mesmo pool (3506) e os mesmos limiares. No nominal, o agrupamento VDM próprio levou a reamostragem de ~44 s (K-Modes clássico) para ~1,6 s.
- **Ressalva de reprodutibilidade:** o fluxo de números aleatórios da geração mudou (sorteios em lote), então os sintéticos e as métricas não reproduzem bit a bit as versões anteriores. O algoritmo e os critérios de aceitação (PCF, filtro de duplicatas, limites) foram mantidos.
- **Testes:** `pytest -q` cobre VDM, espaço de busca misto, domínios dos valores gerados, baselines, metadados e colunas `_best`.
- **Parâmetro `peso_nominal`:** peso do bloco nominal (VDM) no K-Prototypes do cenário misto (padrão 1,0, equivalente ao comportamento anterior).
- **Chave `validation.shuffle`:** passou a ser efetivamente lida (antes era ignorada e a divisão sempre embaralhava).
- **Documentação:** `docs/PARAMETROS.md` (cada parâmetro e o impacto de valores maiores e menores) e `docs/MODALIDADES_REFERENCIA_CONSERVADORA_EXPLORATORIA.md` (comparação e propósito das modalidades, com medições na base SEER).
