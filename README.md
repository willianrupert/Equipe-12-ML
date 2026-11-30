# Equipe 12 — Previsão de Inadimplência (Praso)

Projeto final de **CIN0144 — Aprendizagem de Máquina** (CIn/UFPE, 2026.2), Tema 8: **Praso, Desafio 1: Previsão de Inadimplência**.

O objetivo é estimar a probabilidade de um varejista ficar inadimplente com dois modelos:
- **modelo de aplicação**: usa só os dados disponíveis no cadastro;
- **modelo comportamental**: usa também o histórico de pedidos.

A métrica principal é ROC-AUC, como a Praso pede. No fim, discutimos como esses scores entrariam numa política de crédito.

**Equipe:** Luiz Miguel Freitas da Silva (lmfs3), Mirella Laura Fontinelle Martins (mlfm), Severino João da Cruz Júnior (sjcj2), Willian Neves Rupert Jones (wnrj).

## Dados e confidencialidade

Os dados são reais da Praso e estão sob termo de confidencialidade:
- os CSVs **não são versionados**: o `.gitignore` bloqueia `data/` e `*.csv`;
- os notebooks mostram **só agregados**, nunca linhas de clientes (nada de `df.head()` com dados reais);
- antes de cada commit, confira as saídas dos notebooks, porque o repositório é público.

## Estrutura

```
data/raw/          CSVs originais da Praso (não versionados)
data/processed/    dados limpos gerados pelos notebooks (não versionados)
notebooks/         um notebook por etapa, numerados na ordem de execução
reports/figures/   gráficos usados no relatório e nos slides
src/dados.py               limpeza compartilhada (KAN-1): tipos, datas, registros inválidos, utilitárias de faixas
src/split.py               split treino/teste e folds da validação cruzada, compartilhados (KAN-5)
src/avaliacao.py           AUC por fold e comparação pareada entre configurações (KAN-5)
src/features_aplicacao.py  features e pré-processador do modelo de aplicação (KAN-5)
src/modelo_aplicacao.py    modelos, calibração e scores do modelo de aplicação (KAN-6)
src/features_comportamentais.py  features do histórico de pedidos, na versão escolhida no notebook 04 (KAN-7)
src/explicacao.py          SHAP dos dois modelos, motivos ao cliente e testes internos (explicabilidade)
```

## Etapas (Jira: projeto KAN)

| Etapa | Ticket | Notebook / código | Status |
|---|---|---|---|
| Setup, carregamento e qualidade dos dados | KAN-1 | `notebooks/01_setup_qualidade_dados.ipynb`, `src/dados.py` | em revisão |
| EDA vs. inadimplência | KAN-4 | `notebooks/02_eda_inadimplencia.ipynb` | em revisão |
| Features do modelo de aplicação | KAN-5 | `notebooks/03_features_aplicacao.ipynb`, `src/features_aplicacao.py`, `src/split.py`, `src/avaliacao.py` | em revisão |
| Modelo de aplicação | KAN-6 | `notebooks/05_modelo_aplicacao.ipynb`, `src/modelo_aplicacao.py` | em revisão |
| Agregações do histórico de pedidos | KAN-7 | `notebooks/04_features_comportamentais.ipynb`, `src/features_comportamentais.py` | em revisão |
| Modelo comportamental | KAN-8 | — | a fazer |
| Explicabilidade (SHAP e motivos de recusa) | — | `notebooks/07_explicabilidade.ipynb`, `src/explicacao.py` | em revisão |
| Política de crédito e discussão | KAN-9 | — | a fazer |
| Relatório (até 8 páginas, template Overleaf) | KAN-10 | — | a fazer |
| Slides (15 min, modelo CIn) | KAN-11 | — | a fazer |

Entrega final no Classroom: **25/11/2026** (relatório, slides e link deste repositório).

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
3. Rode os notebooks em ordem, a partir da pasta `notebooks/`:
   ```bash
   cd notebooks && ../.venv/bin/jupyter lab
   ```

Nos notebooks, os dados limpos vêm de `src.dados.carregar_dados_limpos()`. Eles têm as mesmas colunas do CSV original, com os nulos como vieram. As faixas (`"(150, 250]"`) viram categórica ordenada pelo limite inferior, com as categorias fixadas na base inteira, então `.cat.codes` dá o mesmo código em qualquer subconjunto.

> O CSV salvo em `data/processed/` perde o tipo categórico. Não leia esse CSV direto: use sempre `carregar_dados_limpos()`.

## Pipeline

- **Limpeza** (`src/dados.py`): é a única etapa compartilhada. Só faz o que não perde informação nem exige escolha de modelagem: converte tipos, faixas (categórica ordenada) e datas, valida chaves e formatos e ordena os pedidos. Não remove registros: os 2 pedidos com nulo ficam, e a KAN-7 os mantém (o nulo é ignorado só nas estatísticas da coluna que falta).
- **Não fica na limpeza:** criar colunas novas (`_num`, `_ord`, `tem_*`, `atrasou`), escolher ponto médio ou tratamento da última faixa, preencher nulos, agregar pedidos ou cruzar qualquer coluna com o alvo.
- **Features:** cada uma fica com o dono do modelo (KAN-5 e KAN-7). No modelo de aplicação, `criar_features(clientes)` faz as transformações que não aprendem nada dos dados, e `FEATURES_FINAIS` lista as 10 features escolhidas pela ablação (notebook 03, seções 6 a 6.3). No modelo comportamental, `agregar_pedidos(converter_pedidos(pedidos), excluir_ultimo=...)` gera uma linha por cliente com pedidos, e `juntar_clientes` faz o left join com os clientes. Como não há data de referência, há duas hipóteses: (a) o último pedido é anterior à inadimplência e todos os pedidos entram, ou (b) ele é o evento da inadimplência e sai da agregação (`excluir_ultimo=True`). O notebook 04 testa as duas no histórico dos inadimplentes (seção 4.3) e escolhe uma versão só (seção 4.4).
- **Ajuste só no treino:** transformações que dependem dos dados (agrupar categorias raras, imputar, *target encoding*) ficam dentro do `Pipeline` do scikit-learn e são ajustadas só no treino. No modelo de aplicação, é o `montar_preprocessador(colunas)`, feito para modelos de árvore (árvore de decisão e Random Forest), que combinam as features sozinhos (notebook 03, seção 5).
- **Split compartilhado** (`src/split.py`, definido na KAN-5): 80/20, seed 42, estratificado por `inadimplente × tem_pedidos`, para os clientes com pedidos ficarem na mesma proporção no treino e no teste. Fica salvo em `data/processed/split.csv`. A KAN-6 e a KAN-8 leem com `split.carregar_split()` e usam os mesmos folds de validação cruzada (5 folds × 5 repetições) com `split.folds(treino, pedidos)`. O teste é usado uma vez só, na avaliação final.
- **Comparação de modelos** (`src/avaliacao.py`): as configurações são comparadas nos mesmos folds, com o ganho pareado de AUC e o erro padrão corrigido de Nadeau e Bengio (os folds repetidos não são independentes).
- **Modelo de aplicação** (`src/modelo_aplicacao.py`, KAN-6): XGBoost com os parâmetros de `PARAMS_FINAIS` e calibração sigmoide, em `modelo_final()`. Foi escolhido contra árvore de decisão, regressão logística, Random Forest e LightGBM (notebook 05, seção 5). AUC de 0,777 na validação cruzada e 0,798 no teste.
- **Scores do modelo de aplicação:** `data/processed/scores_aplicacao.csv` (não versionado), lido com `modelo_aplicacao.carregar_scores()`. Uma probabilidade calibrada por cliente: fora da amostra no treino (média das 5 repetições dos folds) e do modelo final no teste. As validações cruzadas do notebook 05 ficam em cache em `data/processed/cache_kan6/`; apague a pasta se mudar as features ou o pré-processador.
- **Explicabilidade** (`src/explicacao.py`, notebook 07): SHAP em todas as features dos dois modelos finais, para a explicação interna. A mensagem ao cliente usa só os grupos comunicáveis de `explicacao.CATALOGO` (acionável, muda com o tempo, explicável sem recomendação); os internos (segmento, CNAE, origem, região, ritmo de compra) pesam no score, mas nunca viram motivo. O contrafactual e a sensibilidade à região são só para avaliação interna. O corte de recusa é um só para os dois modelos (0,285): o do índice de Youden (`avaliacao.corte_youden`, máximo de TPR − FPR na ROC), calculado na base toda do treino, com cada cliente pontuado pelo modelo que o avalia.

## Como contribuir

- Uma branch por ticket, com o código do Jira no nome: `kan-5-features-aplicacao`.
- Commits com o ticket na mensagem: `KAN-5: cria flags de presença no iFood`.
- Abra um pull request para `main` e peça revisão de alguém da equipe.
- Novos notebooks seguem a numeração (`03_...`, `04_...`). Código reutilizado por mais de um notebook vai para `src/`.
- Figuras ficam em `reports/figures/`, com o prefixo do ticket (`kan5_...png`).
