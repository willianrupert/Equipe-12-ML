"""Explicabilidade dos modelos de aplicação e comportamental: SHAP, motivos para o cliente e testes internos.

Duas camadas, com papéis diferentes:
- explicação interna: SHAP em todas as features do modelo, sem filtro. É o que o modelo de fato usou e
  serve para a equipe auditar o modelo;
- mensagem ao cliente: só os grupos de features que podem ser comunicados (CATALOGO), com o texto do
  motivo e, quando faz sentido, o que o cliente pode fazer. As features internas continuam no score, mas
  nunca viram motivo.

Os modelos são os finais dos notebooks 05 e 06:
- aplicação: XGBoost calibrado (CalibratedClassifierCV com ensemble=False). O SHAP é calculado no XGBoost
  antes da calibração, em log-odds. A calibração é uma função crescente do score, então a ordem dos
  motivos e o sentido de cada contribuição valem para a probabilidade calibrada;
- comportamental: Random Forest sem calibração. O SHAP fica na escala de probabilidade.

Os testes internos (contrafactual e sensibilidade) recalculam o score com o modelo completo, já calibrado.
Eles dizem o que o modelo responderia com outros valores, não o que aconteceria com o cliente: o modelo
mede associação, não causa.

Uso:
    from src import explicacao as ex
    sv = ex.shap_valores(modelo, X_novo)                 # SHAP por feature, um cliente por linha
    m = ex.motivos(sv.iloc[0], X_novo.iloc[0])           # motivos comunicáveis + diagnóstico interno
    print(ex.mensagem(m, score, corte))                  # texto ao cliente
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from src import modelo_comportamental as mc

# Features de pedidos do modelo comportamental final (notebook 06, seção 3): as 6 de atraso e o intervalo.
PEDIDOS_FINAIS = [*mc.BLOCOS["atraso"], "intervalo_medio_dias"]

# --- Catálogo: o que pode ser dito ao cliente ---

ACIONAVEL = "acionável"
TEMPO = "muda com o tempo"
SEM_RECOMENDACAO = "explicável, sem recomendação"
INTERNO = "interno"
TIPOS = [ACIONAVEL, TEMPO, SEM_RECOMENDACAO, INTERNO]


@dataclass(frozen=True)
class Grupo:
    nome: str
    tipo: str
    features: tuple[str, ...]
    motivo: str = ""   # texto ao cliente; pode ter campos preenchidos por _detalhe
    acao: str = ""     # o que o cliente pode fazer (só nos acionáveis e nos que mudam com o tempo)
    porque_interno: str = ""


CATALOGO = [
    Grupo(
        "Serasa", ACIONAVEL, ("n_credores", "negativado_sem_credor", "socio_negativado"),
        motivo="Há pendências registradas na Serasa: {detalhe}.",
        acao="Regularizar as pendências na Serasa (da empresa e dos sócios) e pedir uma nova análise.",
    ),
    Grupo(
        "Pagamentos à Praso", ACIONAVEL,
        ("atraso_media", "atraso_mediana", "atraso_max", "pct_atraso", "pct_atraso_2d", "atraso_tendencia"),
        motivo="Houve atraso no pagamento de pedidos recentes: {detalhe}.",
        acao="Pagar os próximos pedidos em dia: o histórico recente é o que mais pesa numa nova análise.",
    ),
    Grupo(
        "Tempo de empresa", TEMPO, ("idade_cnpj_ord",),
        motivo="A empresa tem pouco tempo de CNPJ, e empresas mais novas têm, em média, mais risco.",
        acao="Uma nova análise pode ser pedida mais adiante, com mais tempo de empresa.",
    ),
    Grupo(
        "Porte declarado", SEM_RECOMENDACAO, ("capital_social_ord", "natureza"),
        motivo="O porte declarado da empresa (capital social e natureza jurídica) está associado a mais risco.",
    ),
    Grupo(
        "Perfil do negócio", INTERNO, ("segmento_cliente", "cnae_classe"),
        porque_interno="segmento anonimizado e CNAE pouco compreensível para o cliente",
    ),
    Grupo("Origem do cliente", INTERNO, ("fonte_cliente",), porque_interno="dado interno do processo comercial da Praso"),
    Grupo("Região", INTERNO, ("regiao",), porque_interno="recusar pela localização pode ser lido como discriminação geográfica"),
    Grupo(
        "Ritmo de compra", INTERNO, ("intervalo_medio_dias",),
        porque_interno="pode carregar efeito de época (notebook 04, seção 4.2) e não é algo que o cliente deva mudar",
    ),
]
GRUPO_DA_FEATURE = {f: g for g in CATALOGO for f in g.features}
POR_NOME = {g.nome: g for g in CATALOGO}

# Contrafactuais: valores das features acionáveis "resolvidas". Cada valor é uma constante ou uma função da coluna.
_ate_1_dia = lambda s: s.clip(upper=1)  # ponto médio da faixa (0, 2]
CENARIOS = {
    "Serasa regularizada": {"n_credores": 0, "negativado_sem_credor": 0, "socio_negativado": 0},
    # Realista: os atrasos acima de 2 dias passam a ser de 1 a 2 dias (o que não vira motivo na mensagem).
    "sem atraso acima de 2 dias": {
        "atraso_media": _ate_1_dia, "atraso_mediana": _ate_1_dia, "atraso_max": _ate_1_dia,
        "pct_atraso_2d": 0, "atraso_tendencia": lambda s: s.clip(-1, 1),
    },
    # Extremo: nenhum atraso nos 3 últimos pedidos (poucos recorrentes têm esse perfil).
    "todos os pedidos em dia": {f: 0 for f in POR_NOME["Pagamentos à Praso"].features},
}


def catalogo() -> pd.DataFrame:
    """O catálogo como tabela: grupo, tipo, features e o que o cliente recebe."""
    return pd.DataFrame([
        {"grupo": g.nome, "tipo": g.tipo, "features": ", ".join(g.features),
         "motivo ao cliente": g.motivo.replace("{detalhe}", "…") or "—",
         "ação sugerida": g.acao or "—", "por que fica interno": g.porque_interno or "—"}
        for g in CATALOGO
    ]).set_index("grupo")


# --- SHAP ---

def _arvore(modelo) -> Pipeline:
    """O Pipeline (pré-processador + árvore) por trás do modelo final, sem a calibração."""
    if isinstance(modelo, CalibratedClassifierCV):
        if len(modelo.calibrated_classifiers_) != 1:
            raise ValueError("use CalibratedClassifierCV(ensemble=False): com ensemble há um modelo por fold")
        return modelo.calibrated_classifiers_[0].estimator
    return modelo


def escala(modelo) -> str:
    """Escala dos valores SHAP: log-odds (XGBoost) ou probabilidade (Random Forest)."""
    return "probabilidade" if hasattr(_arvore(modelo)[-1], "estimators_") else "log-odds"


def shap_valores(modelo, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP de cada feature do modelo, uma linha por cliente (mesmo índice de X).

    A soma da linha + base_shap(modelo, X) dá o score do modelo sem calibração, na escala de escala(modelo).
    Valor positivo: a feature aumenta o risco desse cliente em relação ao cliente médio do treino.
    """
    pipe = _arvore(modelo)
    Z = pipe[:-1].transform(X)
    valores = shap.TreeExplainer(pipe[-1])(Z).values
    if valores.ndim == 3:  # classificador do scikit-learn: uma saída por classe; fica a da classe 1
        valores = valores[..., 1]
    return pd.DataFrame(valores, index=X.index, columns=Z.columns)


def transformar(modelo, X: pd.DataFrame) -> pd.DataFrame:
    """Features como a árvore as recebe (saída do pré-processador), para colorir os gráficos do SHAP."""
    return _arvore(modelo)[:-1].transform(X)


def base_shap(modelo, X: pd.DataFrame) -> float:
    """Valor de partida do SHAP: o score médio do modelo no treino, na escala de escala(modelo).

    Vem da explicação de um cliente de X, e não de TreeExplainer.expected_value: no XGBoost, esse
    atributo só fica certo depois de a explicação ser calculada.
    """
    pipe = _arvore(modelo)
    base = np.atleast_1d(np.asarray(shap.TreeExplainer(pipe[-1])(pipe[:-1].transform(X.iloc[:1])).base_values)[0])
    return float(base[-1])


def por_grupo(sv: pd.DataFrame) -> pd.DataFrame:
    """Soma o SHAP das features de cada grupo do CATALOGO (features correlacionadas dividem o crédito entre si)."""
    sem_grupo = set(sv.columns) - set(GRUPO_DA_FEATURE)
    if sem_grupo:
        raise ValueError(f"features fora do CATALOGO: {sorted(sem_grupo)}")
    return sv.T.groupby(lambda f: GRUPO_DA_FEATURE[f].nome, sort=False).sum().T


def importancia_global(sv: pd.DataFrame) -> pd.DataFrame:
    """Média do |SHAP| por grupo, com o tipo e a fração do total (soma dos |SHAP| das features do grupo)."""
    imp = sv.abs().T.groupby(lambda f: GRUPO_DA_FEATURE[f].nome).sum().T.mean()
    return pd.DataFrame({
        "tipo": [POR_NOME[g].tipo for g in imp.index],
        "média |SHAP|": imp.values,
        "fração": (imp / imp.sum()).values,
    }, index=imp.index).sort_values("média |SHAP|", ascending=False)


# --- Motivos ao cliente ---

def _detalhe(grupo: str, x: pd.Series) -> str | None:
    """Detalhe factual do motivo, a partir dos valores do cliente. None: o fato não se confirma e o motivo não sai.

    O SHAP positivo diz que o grupo aumentou o risco em relação ao cliente médio; o motivo só é dito ao
    cliente se houver um fato concreto por trás (ex.: ao menos um credor ou um pedido atrasado).
    """
    if grupo == "Serasa":
        partes = []
        n = int(x.get("n_credores", 0))
        if n > 0:
            partes.append(f"{n} credor{'es' if n > 1 else ''} com dívida em aberto")
        if x.get("negativado_sem_credor", 0) == 1:
            partes.append("negativação em nome da empresa")
        if x.get("socio_negativado", 0) == 1:
            partes.append("negativação em nome de um dos sócios")
        return ", ".join(partes) or None
    if grupo == "Pagamentos à Praso":
        # Atraso de até 2 dias pode ser só logística (src/features_comportamentais.py): não vira motivo.
        maximo = x.get("atraso_max", np.nan)
        if pd.isna(maximo) or maximo <= 2:
            return None
        pct = x.get("pct_atraso_2d", np.nan)
        quantos = f"{pct:.0%} dos pedidos com mais de 2 dias de atraso, " if pd.notna(pct) else ""
        return f"{quantos}o maior de cerca de {maximo:.0f} dias"
    return ""  # grupos sem detalhe: o SHAP positivo basta


def motivos(sv_cliente: pd.Series, x_cliente: pd.Series, n: int = 3) -> dict:
    """Motivos de um cliente: os comunicáveis (para a mensagem) e o diagnóstico interno.

    sv_cliente: linha de shap_valores. x_cliente: a mesma linha das features (saída de criar_features/montar_X).
    Devolve:
    - motivos: até `n` grupos comunicáveis que aumentam o risco e têm um fato concreto por trás,
      do maior SHAP para o menor, com o texto e a ação;
    - principal: o grupo de maior SHAP positivo entre todos, inclusive os internos;
    - principal_interno: se esse grupo é interno (o motivo mais forte não pode ser dito ao cliente);
    - fracao_interna: fração do SHAP positivo que vem de grupos internos.
    """
    g = por_grupo(sv_cliente.to_frame().T).iloc[0]
    positivos = g[g > 0].sort_values(ascending=False)
    lista = []
    for nome, valor in positivos.items():
        grupo = POR_NOME[nome]
        if grupo.tipo == INTERNO:
            continue
        detalhe = _detalhe(nome, x_cliente)
        if detalhe is None:
            continue
        lista.append({"grupo": nome, "tipo": grupo.tipo, "shap": float(valor),
                      "motivo": grupo.motivo.format(detalhe=detalhe), "acao": grupo.acao})
        if len(lista) == n:
            break
    internos = sum(v for k, v in positivos.items() if POR_NOME[k].tipo == INTERNO)
    principal = positivos.index[0] if len(positivos) else None
    return {
        "motivos": lista,
        "principal": principal,
        "principal_interno": principal is not None and POR_NOME[principal].tipo == INTERNO,
        "fracao_interna": float(internos / positivos.sum()) if len(positivos) else 0.0,
    }


def mensagem(m: dict, score: float, corte: float) -> str:
    """Texto ao cliente a partir de motivos(). Clientes abaixo do corte recebem só a aprovação.

    O contrafactual não entra: ele é para avaliação interna e, na mensagem, soaria como promessa de aprovação.
    """
    if score < corte:
        return "Crédito aprovado."
    linhas = ["Não foi possível aprovar o crédito agora.", ""]
    if m["motivos"]:
        linhas.append("Principais fatores da análise:")
        linhas += [f"- {item['motivo']}" for item in m["motivos"]]
        acoes = [item["acao"] for item in m["motivos"] if item["acao"]]
        if acoes:
            linhas += ["", "O que pode mudar o resultado:"] + [f"- {a}" for a in acoes]
    else:
        linhas.append("A análise considerou o conjunto do cadastro, sem um fator isolado que possamos destacar.")
    linhas += ["", "Você pode pedir a revisão desta decisão por uma pessoa da equipe de crédito."]
    return "\n".join(linhas)


# --- Testes internos ---

def aplicar_cenario(X: pd.DataFrame, cenario: dict) -> pd.DataFrame:
    """X com as features do cenário trocadas.

    cenario: {coluna: constante ou função da coluna}, como em CENARIOS. Colunas fora de X são ignoradas.
    Só troca o que o cliente tem: atraso_tendencia nulo (1 pedido) continua nulo.
    """
    X2 = X.copy()
    for col, valor in cenario.items():
        if col in X2:
            novo = valor(X2[col]) if callable(valor) else valor
            X2[col] = X2[col].where(X2[col].isna(), novo)
    return X2


def contrafactual(modelo, X: pd.DataFrame, cenario: dict) -> pd.Series:
    """Score do modelo completo (calibrado, se for o caso) com as features do cenário trocadas."""
    return pd.Series(modelo.predict_proba(aplicar_cenario(X, cenario))[:, 1], index=X.index)


def sensibilidade(modelo, X: pd.DataFrame, coluna: str, valores: list) -> pd.DataFrame:
    """Score de cada cliente com `coluna` trocada por cada um de `valores` (uma coluna por valor)."""
    return pd.DataFrame({v: modelo.predict_proba(X.assign(**{coluna: v}))[:, 1] for v in valores}, index=X.index)
