# Equipe 12 — Previsão de Inadimplência (Praso)

Projeto final de **CIN0144 — Aprendizagem de Máquina** (CIn/UFPE, 2026.2), Tema 8: **Praso, Desafio 1: Previsão de Inadimplência**.

A Praso vende a prazo para pequenos varejistas e decide na hora, a partir do CNPJ, quem recebe a mercadoria antes de pagar. Este projeto estima a probabilidade de um varejista não pagar com dois modelos:
- **modelo de aplicação**: usa só os dados do cadastro e avalia os clientes novos;
- **modelo comportamental**: acrescenta o histórico de pedidos e avalia os clientes recorrentes.

A métrica principal é o ROC-AUC, como a Praso pede. A calibração do score é avaliada à parte, porque a política de crédito usa o score como probabilidade. No fim, o projeto discute como os dois scores entram numa política de crédito.

**Equipe:** Luiz Miguel Freitas da Silva (lmfs3), Mirella Laura Fontinelle Martins (mlfm), Severino João da Cruz Júnior (sjcj2), Willian Neves Rupert Jones (wnrj).

## Resultados

| Modelo | Clientes | Algoritmo | AUC na validação cruzada | AUC no teste (IC de 95%) |
|---|---|---|---|---|
| Aplicação | todos (2.400 no treino, 600 no teste) | XGBoost calibrado, 10 variáveis | 0,777 | 0,798 (0,757 a 0,835) |
| Comportamental | recorrentes (531 no treino, 133 no teste) | Random Forest, 17 variáveis | 0,766 (contra 0,691 do modelo de aplicação nos mesmos clientes) | 0,740 (0,638 a 0,835), contra 0,670 |

- **No cadastro, o risco vem de três fontes:** a maturidade da empresa (idade do CNPJ), o histórico na Serasa e o tipo de negócio. Nenhuma variável resolve sozinha: a idade do CNPJ sozinha tem AUC de 0,631, e as três juntas chegam a 0,777.
- **O algoritmo importa pouco:** Random Forest, XGBoost, LightGBM e regressão logística ficam entre 0,762 e 0,777 na validação cruzada.
- **Nos recorrentes, o atraso nos pagamentos é o sinal que falta ao cadastro:** o modelo comportamental ganha 0,075 de AUC (2,0 erros padrão) e acerta o nível do risco, que o modelo de aplicação superestima. No teste, com só 28 inadimplentes recorrentes, o ganho vai na mesma direção, mas o intervalo da diferença inclui o zero.
- **Explicabilidade:** o SHAP agrupado mostra que os dois modelos seguem a análise exploratória, e todo cliente recusado recebe ao menos um motivo que pode ser comunicado.

## Entregas

| Entrega | Onde |
|---|---|
| Relatório (até 8 páginas, template IEEE da disciplina) | `reports/relatorio_overleaf.tex`, compilado no Overleaf com as figuras de `reports/figures/` |
| Discussão da política de crédito (versão longa) | `reports/discussao_politica_credito.md` |
| Notebooks com todo o processo | `notebooks/` (tabela abaixo) |
| Código reutilizado pelos notebooks | `src/` |
| Slides | apresentação no modelo do CIn |

## Dados e confidencialidade

Os dados são reais da Praso e estão sob termo de confidencialidade:
- os CSVs **não são versionados**: o `.gitignore` bloqueia `data/`, `*.csv` e `*.parquet`;
- os notebooks, o relatório e os slides mostram **só agregados**, nunca linhas de clientes. Os exemplos de mensagem ao cliente usam perfis fictícios;
- antes de cada commit, confira as saídas dos notebooks, porque o repositório é público.

## Notebooks

Cada notebook alterna pergunta, código e leitura do resultado, e termina com um resumo das decisões. Eles devem rodar em ordem, porque os últimos leem o split e os scores salvos pelos anteriores.

| Notebook | O que faz | Seção do relatório |
|---|---|---|
| `01_setup_qualidade_dados` | carrega as duas tabelas, confere chaves, formatos, nulos e duplicatas e define a limpeza compartilhada | II-A, II-B |
| `02_eda_inadimplencia` | análise exploratória contra o alvo: univariada, bivariada, interações e tempo; termina com as hipóteses e as questões levantadas | II-A |
| `03_features_aplicacao` | cria as 23 variáveis do cadastro, define o split e os folds e escolhe as 10 finais por ablação | II-B, II-C, II-D |
| `04_features_comportamentais` | agrega o histórico de pedidos em 16 variáveis por cliente e verifica que usar todos os pedidos não é vazamento | II-D |
| `05_modelo_aplicacao` | compara árvore de decisão, logística, Random Forest, XGBoost e LightGBM, calibra o modelo final e avalia no teste | III, IV-A |
| `06_modelo_comportamental` | escolhe as variáveis de pedidos, a população de treino e o algoritmo; avalia no teste, com matriz de confusão | III-D, IV-B |
| `07_explicabilidade` | SHAP por grupo, motivos de recusa, contrafactuais, sensibilidade à região e o corte de exemplo (Youden) | IV-C, V-A |

## Estrutura

```
data/raw/                        CSVs originais da Praso (não versionados)
data/processed/                  dados limpos, split, scores e caches gerados pelos notebooks (não versionados)
notebooks/                       um notebook por etapa, numerados na ordem de execução
reports/                         relatório, discussão da política de crédito e figuras
reports/figures/                 gráficos usados no relatório e nos slides
src/dados.py                     limpeza compartilhada: tipos, faixas, datas e checagens de qualidade
src/split.py                     split treino/teste e folds da validação cruzada, compartilhados pelos dois modelos
src/avaliacao.py                 AUC por fold, comparação pareada com erro padrão corrigido e métricas por corte
src/features_aplicacao.py        variáveis e pré-processador do modelo de aplicação
src/modelo_aplicacao.py          modelos, espaços de busca, calibração e scores do modelo de aplicação
src/features_comportamentais.py  agregação do histórico de pedidos em variáveis por cliente
src/modelo_comportamental.py     modelos, validação nos recorrentes e scores do modelo comportamental
src/explicacao.py                SHAP dos dois modelos, catálogo de grupos e motivos ao cliente
```

## Como executar

1. Baixe os CSVs do material "Praso - Dados" no Classroom e coloque-os em `data/raw/`:
   - `credito_aplicacao_clientes_final.csv`
   - `credito_comportamental_pedidos_final.csv`
2. Crie o ambiente (Python 3.12) e instale as dependências:
   ```bash
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   ```
   Sem `uv`: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`
3. Rode os notebooks em ordem, de 01 a 07, a partir da pasta `notebooks/`:
   ```bash
   cd notebooks && ../.venv/bin/jupyter lab
   ```

Os dados limpos vêm sempre de `src.dados.carregar_dados_limpos()`. As faixas (`"(150, 250]"`) viram categórica ordenada pelo limite inferior, com as categorias fixadas na base inteira, então `.cat.codes` dá o mesmo código em qualquer subconjunto.

> O CSV salvo em `data/processed/` perde o tipo categórico. Não leia esse CSV direto: use sempre `carregar_dados_limpos()`.

As validações cruzadas dos notebooks 05 e 06 ficam em cache em `data/processed/cache_kan6/` e `data/processed/cache_kan8/`. Apague a pasta correspondente se mudar as variáveis ou o pré-processador.

## Pipeline e decisões

- **Limpeza** (`src/dados.py`): é a única etapa compartilhada e só faz o que não perde informação: converte tipos, faixas e datas, valida chaves e formatos e ordena os pedidos. Nenhum registro é removido. Os 2 pedidos com nulo ficam, e o nulo é ignorado só na estatística da coluna que falta. Os pedidos do mesmo cliente no mesmo dia têm identificadores diferentes e são mantidos como pedidos distintos.
- **O alvo:** indica se o cliente pagou uma compra posterior às da tabela de pedidos. Todos os pedidos da tabela foram pagos, inclusive o último de cada inadimplente, então os pedidos são o histórico anterior ao alvo, e o modelo comportamental usa todos eles sem vazamento (notebook 04, seção 4). Os 78% sem pedidos são clientes novos, cujo histórico não foi liberado.
- **Split** (`src/split.py`): 80/20, semente 42, estratificado por `inadimplente × tem pedidos`, salvo em `data/processed/split.csv`. Sem datas, a divisão não pode ser temporal. Todas as escolhas usam validação cruzada estratificada com 5 folds e 5 repetições, nos mesmos folds para os dois modelos.
- **Comparação de modelos** (`src/avaliacao.py`): o ganho de AUC é pareado, fold a fold, com o erro padrão corrigido de Nadeau e Bengio, porque os folds repetidos reaproveitam clientes. Um item ou modelo mais complexo só entra se ganhar mais de um erro padrão.
- **Desbalanceamento:** com 31,3% de inadimplentes, não há reamostragem nem peso de classe. O AUC não depende da proporção entre as classes, e reamostrar estragaria a calibração. O desbalanceamento é tratado na escolha do corte.
- **Modelo de aplicação** (`src/features_aplicacao.py`, `src/modelo_aplicacao.py`): `criar_features(clientes)` gera as 23 variáveis, e `FEATURES_FINAIS` lista as 10 escolhidas pela ablação (notebook 03). O modelo final é o XGBoost de `PARAMS_FINAIS`, com calibração sigmoide (`modelo_final()`). Os scores ficam em `data/processed/scores_aplicacao.csv`, lidos com `modelo_aplicacao.carregar_scores()`.
- **Modelo comportamental** (`src/features_comportamentais.py`, `src/modelo_comportamental.py`): `agregar_pedidos(converter_pedidos(pedidos))` gera uma linha por cliente com pedidos. O modelo é treinado e avaliado só nos recorrentes, com as 10 variáveis do cadastro, 6 de atraso e o intervalo médio entre pedidos (`BLOCOS`). O final é a Random Forest com os parâmetros-base, sem calibração. Os scores ficam em `data/processed/scores_comportamental.csv`, lidos com `modelo_comportamental.carregar_scores()`.
- **Uso do teste:** no modelo de aplicação, o teste é usado uma única vez, na avaliação final. No comportamental, versões intermediárias também foram avaliadas no teste, mas as mudanças entre elas vieram do escopo do modelo, do significado das variáveis e da regra da calibração, e o algoritmo foi escolhido só na validação cruzada (notebook 06, seção 9).
- **Explicabilidade** (`src/explicacao.py`, notebook 07): SHAP em todas as variáveis dos dois modelos, somado por grupo. A mensagem ao cliente usa só os grupos comunicáveis de `explicacao.CATALOGO` (acionável, muda com o tempo, explicável sem recomendação). Os grupos internos (perfil do negócio, origem do cliente, região, ritmo de compra) pesam no score, mas nunca viram motivo.
- **Corte de exemplo:** 0,285, pelo índice de Youden (`avaliacao.corte_youden`), com cada cliente pontuado pelo modelo que o avalia. É uma ilustração do que uma escolha de corte implica, e não a política: o corte é uma decisão de negócio, que pesa o custo de aprovar quem não paga contra o de recusar quem pagaria.

## Limitações

- A base não tem datas de cadastro, da compra que define o alvo nem da consulta à Serasa. Por isso a validação é aleatória, e a dependência do modelo em relação à Serasa é medida à parte (notebook 03).
- O histórico traz no máximo os 3 pedidos mais recentes de cada cliente, o que impede contar os pedidos e aplicar a definição de cliente ativo (compra nos últimos 30 dias) do enunciado.
- Só 28 inadimplentes do teste têm pedidos, então a avaliação do modelo comportamental no teste tem intervalos largos.
- A base só tem clientes que receberam crédito. Os negados no passado não aparecem.

## Convenções

- Notebooks novos seguem a numeração (`08_...`). Código usado por mais de um notebook vai para `src/`.
- Figuras ficam em `reports/figures/`.
- Commits com prefixo `feat:`, `fix:` ou `add:`, e um pull request para `main` revisado por alguém da equipe.
