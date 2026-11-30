"""Validação cruzada e comparação pareada de configurações (KAN-5, KAN-6, KAN-8).

As configurações comparadas usam os mesmos folds (src.split.folds), então a
comparação é pareada: fold a fold, nos mesmos clientes.

Os folds da validação cruzada repetida reaproveitam clientes, então os AUCs não
são independentes e o erro padrão simples (desvio / raiz do nº de folds) sai
pequeno demais. comparar() usa a correção de Nadeau e Bengio (2003), que leva
em conta a sobreposição entre os folds.

Uso:
    aucs = auc_por_fold(pipeline, X_treino, y_treino, folds)
    comparar(aucs_com_a_feature, aucs_sem_a_feature, folds)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import cross_validate


def auc_por_fold(modelo, X, y, folds: list[tuple]) -> np.ndarray:
    """ROC-AUC de `modelo` (de preferência um Pipeline com o pré-processador) em cada fold de validação."""
    res = cross_validate(modelo, X, y, cv=folds, scoring="roc_auc", error_score="raise")
    return res["test_score"]


def comparar(auc_com: np.ndarray, auc_sem: np.ndarray, folds: list[tuple]) -> dict:
    """Quanto um item (feature, bloco, opção) acrescenta ao AUC, com erro padrão corrigido.

    ganho = média de (auc_com - auc_sem) nos mesmos folds. Regra da KAN-5: o item
    "acrescenta" se o ganho passa de 1 erro padrão corrigido, "atrapalha" se a perda
    passa de 1 erro padrão, e é "neutro" no meio.
    """
    d = np.asarray(auc_com) - np.asarray(auc_sem)
    n_treino, n_validacao = len(folds[0][0]), len(folds[0][1])
    erro_padrao = float(np.sqrt((1 / len(d) + n_validacao / n_treino) * d.var(ddof=1)))
    ganho = float(d.mean())
    veredito = "acrescenta" if ganho > erro_padrao else "atrapalha" if ganho < -erro_padrao else "neutro"
    # Sem variação (ex: o modelo ignora o item e dá o mesmo AUC em todos os folds): a razão fica 0 se não há ganho
    razao = ganho / erro_padrao if erro_padrao > 0 else (0.0 if ganho == 0 else float(np.sign(ganho)) * np.inf)
    return {"ganho": ganho, "erro padrão": erro_padrao, "ganho / erro padrão": razao, "veredito": veredito}


def auc_por_fold_e_grupo(modelo, X, y, folds: list[tuple], grupos: pd.Series) -> pd.DataFrame:
    """ROC-AUC em cada fold, na validação inteira e dentro de cada grupo (ex: com e sem registro na Serasa).

    O modelo é treinado no treino do fold, como em auc_por_fold; só a avaliação é separada por grupo.
    Devolve um DataFrame com uma linha por fold e uma coluna por grupo, mais a coluna "todos".
    """
    linhas = []
    for treino, validacao in folds:
        m = clone(modelo).fit(X.iloc[treino], y.iloc[treino])
        score = m.predict_proba(X.iloc[validacao])[:, 1]
        y_val, g_val = y.iloc[validacao].to_numpy(), grupos.iloc[validacao].to_numpy()
        linha = {"todos": roc_auc_score(y_val, score)}
        for g in pd.unique(grupos):
            linha[g] = roc_auc_score(y_val[g_val == g], score[g_val == g])
        linhas.append(linha)
    return pd.DataFrame(linhas)


def corte_youden(y, score) -> float:
    """Corte de recusa pelo índice de Youden: o ponto da curva ROC que maximiza TPR − FPR.

    TPR = inadimplentes recusados / inadimplentes; FPR = adimplentes recusados / adimplentes. Recusa quem tem
    score >= corte. A usar com scores fora da amostra do treino, nunca do teste.
    O Youden pesa igualmente as duas taxas: equivale a supor que aprovar um inadimplente custa
    (adimplentes / inadimplentes) vezes o que se perde recusando um adimplente.
    """
    fpr, tpr, cortes = roc_curve(np.asarray(y), np.asarray(score))
    return float(cortes[int(np.argmax(tpr - fpr))])


def metricas_decisao(y, score, corte: float) -> dict:
    """Métricas da decisão recusa (score >= corte) / aprova, com inadimplente = classe positiva.

    precisão: dos recusados, quantos não pagaram; recall: dos que não pagaram, quantos foram recusados;
    especificidade: dos que pagaram, quantos foram aprovados; calote nos aprovados: inadimplência
    da carteira aprovada (sem modelo, aprovando todos, seria a taxa da base).
    """
    y, recusa = np.asarray(y), np.asarray(score) >= corte
    tp, fp = int((recusa & (y == 1)).sum()), int((recusa & (y == 0)).sum())
    fn, tn = int((~recusa & (y == 1)).sum()), int((~recusa & (y == 0)).sum())
    precisao = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "corte": corte,
        "precisão": precisao,
        "recall": recall,
        "especificidade": tn / (tn + fp) if tn + fp else 0.0,
        "F1": 2 * precisao * recall / (precisao + recall) if precisao + recall else 0.0,
        "acurácia": (tp + tn) / len(y),
        "% aprovados": 1 - recusa.mean(),
        "calote nos aprovados": fn / (fn + tn) if fn + tn else 0.0,
    }

