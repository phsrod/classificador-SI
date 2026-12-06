"""Leitura da base Wisconsin Diagnostic Breast Cancer (WDBC)."""

from pathlib import Path

import pandas as pd


CAMINHO_DA_BASE = Path(__file__).resolve().parents[1] / "dataset" / "wdbc.data"

CARACTERISTICAS_DOS_NUCLEOS = (
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
)

# O arquivo traz primeiro as médias, depois os erros-padrão e, por último,
# as médias dos três maiores valores de cada característica.
COLUNAS_DAS_MEDIDAS = [
    f"{caracteristica}_{resumo}"
    for resumo in ("mean", "se", "worst")
    for caracteristica in CARACTERISTICAS_DOS_NUCLEOS
]
COLUNAS_DA_BASE = ["id", "diagnosis", *COLUNAS_DAS_MEDIDAS]
CODIGOS_DO_DIAGNOSTICO = {"B": 0, "M": 1}


def load_data(caminho: str | Path = CAMINHO_DA_BASE) -> tuple[pd.DataFrame, pd.Series]:
    """Lê o WDBC e retorna as 30 medidas (X) e o diagnóstico de cada caso (y)."""
    # A primeira linha já é um caso. Os nomes das colunas vêm do dicionário da base.
    dados = pd.read_csv(caminho, header=None)
    quantidade_de_colunas = dados.shape[1]
    if quantidade_de_colunas != len(COLUNAS_DA_BASE):
        raise ValueError(
            f"A base WDBC deve ter {len(COLUNAS_DA_BASE)} colunas. "
            f"O arquivo tem {quantidade_de_colunas}."
        )
    dados.columns = COLUNAS_DA_BASE

    diagnosticos = dados["diagnosis"]
    if not diagnosticos.isin(CODIGOS_DO_DIAGNOSTICO).all():
        raise ValueError("Cada caso deve ter diagnóstico B (benigno) ou M (maligno).")

    # Separamos as medições e verificamos se estão prontas para o treinamento.
    medidas = dados[COLUNAS_DAS_MEDIDAS].apply(pd.to_numeric, errors="raise")
    tem_valores_ausentes = medidas.isna().any(axis=None)
    tem_valores_infinitos = medidas.isin([float("-inf"), float("inf")]).any(axis=None)
    if tem_valores_ausentes or tem_valores_infinitos:
        raise ValueError("As medidas da base WDBC devem ser completas e finitas.")

    # O código 1 indica a classe maligna, usada como positiva nas métricas.
    diagnosticos_codificados = diagnosticos.map(CODIGOS_DO_DIAGNOSTICO)
    return medidas, diagnosticos_codificados
