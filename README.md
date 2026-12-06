# classificador-SI

Classificação de casos benignos e malignos da base Wisconsin Diagnostic Breast Cancer (WDBC) com um perceptron multicamadas (MLP) do scikit-learn.

## Organização do projeto

```text
classificador-SI/
├── dataset/
│   ├── wdbc.data
│   └── wdbc.names
├── src/
│   ├── data.py
│   └── mlp.py
├── results/
│   ├── divisao_dados.csv
│   ├── pre_selecao.csv
│   ├── metricas_por_classe.csv
│   └── matriz_confusao.csv
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Arquivos de `src/`

- [`data.py`](src/data.py) lê e valida os 569 registros de `wdbc.data`. Entrega as 30 medidas em `X` e o diagnóstico em `y` (`0` para benigno e `1` para maligno). O identificador do caso fica fora das entradas.
- [`mlp.py`](src/mlp.py) compara as arquiteturas, retreina a vencedora, avalia o teste final e exporta as tabelas em `results/`.

## MLP e metodologia

O MLP tem **30 entradas e uma saída binária**. As arquiteturas candidatas são `(4,)`, `(8,)`, `(16,)`, `(8, 4)` e `(16, 8)`. Cada número indica quantos neurônios há na camada oculta correspondente.

| Configuração | Valor |
| --- | --- |
| Ativação das camadas ocultas | ReLU |
| Otimizador | L-BFGS (`lbfgs`) |
| Regularização L2 | `alpha=0.01` |
| Limite de iterações | `max_iter=2000` |
| Semente aleatória | `42` |

1. **Divisão estratificada.** São reservados 80% da base para desenvolvimento (455 casos) e 20% para teste final (114 casos).
2. **Validação cruzada.** O `GridSearchCV` avalia cada arquitetura nos mesmos cinco folds estratificados e embaralhados. Cada rodada usa 364 casos para treino e 91 para validação.
3. **Padronização.** O `StandardScaler` fica no `Pipeline` antes do MLP. Em cada rodada, ele calcula a média e o desvio-padrão das medidas usando apenas o treino e aplica a transformação à validação.
4. **Seleção.** Vence o maior **F1-macro médio** nos cinco folds. Os desempates seguem pelo menor desvio-padrão e, em seguida, pelo menor número de parâmetros treináveis.
5. **Teste final.** Um novo `Pipeline` com a arquitetura vencedora é treinado nos 455 casos e avaliado nos 114 reservados. São geradas a matriz de confusão e as métricas por classe (precisão, sensibilidade, especificidade, F1 e número de casos).

## Como executar

Coloque `wdbc.data` em `dataset/`. A base e o dicionário `wdbc.names` estão disponíveis na [UCI Machine Learning Repository](https://doi.org/10.24432/C5DW2B).

Execute os comandos abaixo no PowerShell, a partir da raiz do projeto.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.mlp
```

As tabelas aparecem no terminal e são salvas como CSV em `results/`.
