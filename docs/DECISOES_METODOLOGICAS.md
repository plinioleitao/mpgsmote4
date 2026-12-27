# Decisões metodológicas e limitações

1. Os cenários ordinal, nominal e misto são hipóteses experimentais globais. Ordinal = todos os atributos ordinais; nominal = todos nominais; misto = tipo de cada atributo lido de `dados/metadados.csv` (único cenário que usa esse arquivo). Não significam que todas as variáveis sejam semanticamente ordinais ou nominais.
2. O mapeamento numérico das categorias SEER precisa ser confrontado com o dicionário de dados oficial antes da interpretação científica.
3. O MPG ordinal usa K-Means/Euclidiana e arredonda a interpolação sintética ao inteiro mais próximo. Esse arredondamento é uma variante operacional que deve ser relatada.
4. O MPG nominal usa K-Modes com dissimilaridade **VDM** (Value Difference Metric), não Hamming: o VDM, estimado só no treino do fold, é usado na formação dos clusters da maioria, na atribuição de objetos ao cluster (inclusive candidatos sintéticos) e na busca de vizinhos. As modas continuam sendo os valores mais frequentes por cluster. Os códigos não são interpretados como magnitudes.
5. O pool é formado por exemplos verdes e por uma fração `alpha` dos amarelos; vermelhos são excluídos.
6. A filtragem `Sobreposicao=0` compara candidatos com observações originais do conjunto de treino. A implementação não faz deduplicação global entre os sintéticos já aceitos.
7. A reamostragem ocorre dentro de cada fold de treino. O fold de teste nunca participa da geração sintética.
8. Classificadores recebem previsões de `predict()`; não há ajuste de limiar, `predict_proba` ou `decision_function`.
9. A codificação One-Hot nominal é ajustada dentro do pipeline de cada fold e vale para os modelos que não dependem de distância. O KNN (nominal e misto) usa VDM nos atributos nominais, via `VDMEncoder` ajustado no treino do fold e distância de Manhattan; no misto, os numéricos/ordinais entram com min-max.
10. O código é uma base experimental reproduzível, não uma validação científica dos valores de parâmetros. Faça piloto, testes e auditoria dos resultados antes de executar a campanha completa.
11. No cenário misto, o agrupamento da maioria é um K-Prototypes: média e distância euclidiana quadrática (espaço padronizado) nos numéricos/ordinais; moda e VDM (normalizado em [0, 1]) nos nominais, com peso 1 para os dois blocos por padrão. O peso do bloco nominal é configurável pelo parâmetro `peso_nominal` (padrão 1,0; ver `docs/PARAMETROS.md`). A vizinhança usa min-max nos numéricos/ordinais e VDM nos nominais.
12. O VDM depende das probabilidades P(classe | valor) estimadas no treino; categorias raras produzem estimativas instáveis. Categorias ausentes do treino recebem a distribuição a priori das classes no KNN.
13. Não há opção Hamming/K-Modes clássico: atributos nominais usam sempre VDM (`vdm_q` = 1 ou 2).
