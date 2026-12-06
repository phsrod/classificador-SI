"""Compara arquiteturas de MLP no WDBC e avalia a vencedora no teste final."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import load_data


ARQUITETURAS = [(4,), (8,), (16,), (8, 4), (16, 8)]
SEMENTE = 42
NUMERO_DE_FOLDS = 5
PASTA_DE_RESULTADOS = Path(__file__).resolve().parents[1] / "results"


def criar_pipeline(arquitetura: tuple[int, ...]) -> Pipeline:
    """Monta o MLP com uma padronização ajustada no treino de cada rodada."""
    mlp = MLPClassifier(
        hidden_layer_sizes=arquitetura,
        activation="relu",
        solver="lbfgs",
        alpha=0.01,
        max_iter=2000,
        random_state=SEMENTE,
    )
    return Pipeline([("padronizacao", StandardScaler()), ("mlp", mlp)])


def contar_parametros(arquitetura: tuple[int, ...], numero_de_entradas: int) -> int:
    """Conta os pesos e vieses de uma rede com uma saída binária."""
    camadas = (numero_de_entradas, *arquitetura, 1)
    total = 0
    for camada_anterior, camada_atual in zip(camadas, camadas[1:]):
        # Cada neurônio recebe um peso por entrada e tem um viés próprio.
        total += camada_anterior * camada_atual + camada_atual
    return total


def comparar_arquiteturas(
    X_desenvolvimento: pd.DataFrame, y_desenvolvimento: pd.Series
) -> pd.DataFrame:
    """Avalia todas as arquiteturas nos mesmos folds e ordena pelo critério de seleção."""
    validacao = StratifiedKFold(
        n_splits=NUMERO_DE_FOLDS, shuffle=True, random_state=SEMENTE
    )
    busca = GridSearchCV(
        estimator=criar_pipeline(ARQUITETURAS[0]),
        param_grid={"mlp__hidden_layer_sizes": ARQUITETURAS},
        scoring="f1_macro",
        cv=validacao,
        refit=False,
        error_score="raise",
    )
    busca.fit(X_desenvolvimento, y_desenvolvimento)

    resultados = busca.cv_results_
    arquiteturas_avaliadas = [
        candidato["mlp__hidden_layer_sizes"] for candidato in resultados["params"]
    ]
    colunas = {
        "arquitetura": arquiteturas_avaliadas,
        "parametros_treinaveis": [
            contar_parametros(arquitetura, X_desenvolvimento.shape[1])
            for arquitetura in arquiteturas_avaliadas
        ],
    }
    for fold in range(NUMERO_DE_FOLDS):
        colunas[f"fold_{fold + 1}"] = resultados[f"split{fold}_test_score"]
    colunas["f1_macro_medio"] = resultados["mean_test_score"]
    colunas["desvio_padrao"] = resultados["std_test_score"]

    # A ordenação usa os valores completos. O arredondamento é só para exibição.
    tabela = pd.DataFrame(colunas).sort_values(
        ["f1_macro_medio", "desvio_padrao", "parametros_treinaveis"],
        ascending=[False, True, True],
        ignore_index=True,
    )
    tabela["selecionada"] = tabela.index == 0
    return tabela


def resumir_divisao(y_desenvolvimento: pd.Series, y_teste: pd.Series) -> pd.DataFrame:
    """Registra a quantidade de casos de cada classe após a divisão estratificada."""
    conjuntos = [("desenvolvimento", y_desenvolvimento), ("teste_final", y_teste)]
    return pd.DataFrame(
        [
            {
                "conjunto": nome,
                "casos": len(diagnosticos),
                "benignos": (diagnosticos == 0).sum(),
                "malignos": (diagnosticos == 1).sum(),
            }
            for nome, diagnosticos in conjuntos
        ]
    )


def avaliar_teste_final(
    modelo: Pipeline, X_teste: pd.DataFrame, y_teste: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gera as métricas por classe e a matriz de confusão."""
    previsoes = modelo.predict(X_teste)
    rotulos = [0, 1]
    classes = ["benigno", "maligno"]
    precisoes, sensibilidades, valores_f1, casos_reais = precision_recall_fscore_support(
        y_teste, previsoes, labels=rotulos, zero_division=0
    )
    sensibilidade_benignos, sensibilidade_malignos = sensibilidades

    # Com duas classes, a especificidade de uma é a sensibilidade da outra.
    metricas_por_classe = pd.DataFrame(
        {
            "classe": classes,
            "precisao": precisoes,
            "sensibilidade": sensibilidades,
            "especificidade": [sensibilidade_malignos, sensibilidade_benignos],
            "f1": valores_f1,
            "casos_reais": casos_reais,
        }
    )

    # As linhas representam as classes reais e as colunas, as classes previstas.
    matriz = pd.DataFrame(
        confusion_matrix(y_teste, previsoes, labels=rotulos),
        index=pd.Index(classes, name="classe_real"),
        columns=["previsto_benigno", "previsto_maligno"],
    ).reset_index()
    return metricas_por_classe, matriz


def executar_experimento() -> None:
    """Separa o teste, seleciona a arquitetura, avalia e salva as tabelas."""
    X, y = load_data()
    X_desenvolvimento, X_teste, y_desenvolvimento, y_teste = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEMENTE
    )

    tabela_de_pre_selecao = comparar_arquiteturas(X_desenvolvimento, y_desenvolvimento)
    arquitetura_escolhida = tabela_de_pre_selecao.loc[0, "arquitetura"]
    modelo = criar_pipeline(arquitetura_escolhida)
    modelo.fit(X_desenvolvimento, y_desenvolvimento)
    metricas_por_classe, matriz = avaliar_teste_final(modelo, X_teste, y_teste)

    tabela_de_divisao = resumir_divisao(y_desenvolvimento, y_teste)
    tabelas = [
        ("Divisão dos dados", "divisao_dados.csv", tabela_de_divisao),
        ("Pré-seleção das arquiteturas", "pre_selecao.csv", tabela_de_pre_selecao),
        ("Métricas por classe no teste final", "metricas_por_classe.csv", metricas_por_classe),
        ("Matriz de confusão do teste final", "matriz_confusao.csv", matriz),
    ]
    PASTA_DE_RESULTADOS.mkdir(parents=True, exist_ok=True)
    for titulo, nome_do_arquivo, tabela in tabelas:
        caminho_da_tabela = PASTA_DE_RESULTADOS / nome_do_arquivo
        tabela.to_csv(caminho_da_tabela, index=False, encoding="utf-8-sig")
        print(f"\n{titulo}")
        print(tabela.to_string(index=False, float_format=lambda valor: f"{valor:.4f}"))
    print(f"\nTabelas salvas em {PASTA_DE_RESULTADOS}")


if __name__ == "__main__":
    executar_experimento()
