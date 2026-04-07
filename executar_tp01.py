"""
Execução completa em linha de comando (sem Jupyter).
Útil para gerar PNG/PDF em servidores ou quando nbconvert não está instalado.

Uso:
  set MPLBACKEND=Agg
  python executar_tp01.py

No PowerShell:
  $env:MPLBACKEND='Agg'; python executar_tp01.py
"""
from __future__ import annotations

import os
import time
import tracemalloc

if os.environ.get("MPLBACKEND", "").lower() != "agg":
    os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

RANDOM_STATE = 42
K_VALUES = [1, 3, 5, 7]

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    try:
        plt.style.use("seaborn-whitegrid")
    except OSError:
        pass
plt.rcParams["figure.figsize"] = (6, 4)
plt.rcParams["font.size"] = 10


def distancias_euclidianas(X_treino: np.ndarray, x: np.ndarray) -> np.ndarray:
    diff = X_treino - x
    return np.sqrt(np.sum(diff * diff, axis=1))


def knn_prever_manual(X_treino, y_treino, X_teste, k: int) -> np.ndarray:
    if k < 1 or k > len(X_treino):
        raise ValueError("k inválido para o tamanho do conjunto de treino")
    previsoes = np.empty(len(X_teste), dtype=int)
    for i, x in enumerate(X_teste):
        d = distancias_euclidianas(X_treino, x)
        indices_vizinhos = np.argpartition(d, k - 1)[:k]
        indices_vizinhos = indices_vizinhos[np.argsort(d[indices_vizinhos])]
        rotulos = y_treino[indices_vizinhos]
        valores, contagens = np.unique(rotulos, return_counts=True)
        previsoes[i] = int(valores[np.argmax(contagens)])
    return previsoes


def avaliar_classificador(nome, y_verdade, y_pred, k, target_names):
    acc = accuracy_score(y_verdade, y_pred)
    prec = precision_score(y_verdade, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_verdade, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_verdade, y_pred)
    print(f"\n=== {nome} | k={k} ===")
    print(f"Acurácia: {acc:.4f} | Precisão (macro): {prec:.4f} | Revocação (macro): {rec:.4f}")
    print("Matriz de confusão:")
    print(cm)
    print(classification_report(y_verdade, y_pred, target_names=target_names, zero_division=0))
    return {"accuracy": acc, "precision_macro": prec, "recall_macro": rec, "confusion_matrix": cm}


def plot_matriz_confusao(cm, titulo, ax, target_names):
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=target_names,
        yticklabels=target_names,
        ylabel="Verdadeiro",
        xlabel="Predito",
        title=titulo,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    lim = cm.max() if cm.max() > 0 else 1
    thresh = lim / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )


def medir_tempo_memoria_prever_manual(X_train, y_train, X_test, k):
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = knn_prever_manual(X_train, y_train, X_test, k)
    elapsed = time.perf_counter() - t0
    mem_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return elapsed, mem_peak


def medir_tempo_memoria_prever_sklearn(X_train, y_train, X_test, k):
    clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    clf.fit(X_train, y_train)
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = clf.predict(X_test)
    elapsed = time.perf_counter() - t0
    mem_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return elapsed, mem_peak


def gerar_relatorio_pdf(df_comp, path_pdf="relatorio.pdf"):
    conclusao = (
        "Nesta atividade, o KNN foi implementado manualmente (distância euclidiana e votação majoritária) "
        "e comparado ao KNeighborsClassifier do scikit-learn, usando a base Iris com particionamento "
        "estratificado 80/20 (seed=42). Para k em {1,3,5,7}, as métricas de acurácia, precisão e revocação "
        "(média macro entre as classes) ficaram praticamente idênticas entre as duas implementações, "
        "o que é esperado quando a regra de decisão e a métrica de distância são as mesmas. "
        "Pequenas diferenças numéricas podem surgir apenas em caso de empates na votação, dependendo "
        "de como o desempate é feito internamente na biblioteca. "
        "O tempo de inferência do modelo manual em Python puro costuma ser maior que o sklearn, "
        "que utiliza estruturas otimizadas; o pico de memória medido via tracemalloc reflete principalmente "
        "alocações temporárias durante o laço de predição e não substitui um perfilamento rigoroso. "
        "Em síntese, a implementação manual valida o entendimento do algoritmo, enquanto a versão sklearn "
        "é preferível em aplicações por eficiência e integração com o ecossistema de ML."
    )

    linhas_tabela = []
    for _, row in df_comp.iterrows():
        linhas_tabela.append(
            f"k={int(row['k'])} | manual: acc={row['acc_manual']:.4f}, P={row['prec_manual']:.4f}, R={row['rec_manual']:.4f}, "
            f"t={row['tempo_s_manual']*1000:.2f} ms | sklearn: acc={row['acc_sklearn']:.4f}, P={row['prec_sklearn']:.4f}, "
            f"R={row['rec_sklearn']:.4f}, t={row['tempo_s_sklearn']*1000:.2f} ms"
        )

    with PdfPages(path_pdf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.clf()
        y = 0.97
        dy = 0.028
        fig.text(0.08, y, "GCC 128 — TP01 KNN: comparação manual × sklearn", fontsize=14, fontweight="bold")
        y -= dy * 1.5
        fig.text(
            0.08,
            y,
            "Discentes: Guilherme Resende Mendes da Silva e Gabriel Andrade Carvalho",
            fontsize=10,
        )
        y -= dy * 1.3
        fig.text(
            0.08,
            y,
            "Base: Iris | Partição: 80% treino / 20% teste (estratificada) | Distância: euclidiana",
            fontsize=10,
        )
        y -= dy * 2
        fig.text(0.08, y, "Resumo quantitativo por k:", fontsize=11, fontweight="bold")
        y -= dy
        for linha in linhas_tabela:
            fig.text(0.08, y, linha, fontsize=8.5, family="monospace")
            y -= dy * 0.95
        y = min(y, 0.40)
        y -= dy
        fig.text(0.08, y, "Conclusão:", fontsize=11, fontweight="bold")
        y -= dy
        words = conclusao.split()
        linha_txt = ""
        max_chars = 92
        buf = []
        for w in words:
            teste = (linha_txt + " " + w).strip()
            if len(teste) <= max_chars:
                linha_txt = teste
            else:
                if linha_txt:
                    buf.append(linha_txt)
                linha_txt = w
        if linha_txt:
            buf.append(linha_txt)
        for parte in buf:
            fig.text(0.08, y, parte, fontsize=9)
            y -= dy * 0.85
            if y < 0.06:
                break
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    print(f"Salvo: {path_pdf}")


def main():
    iris = load_iris()
    X = iris.data.astype(np.float64)
    y = iris.target
    target_names = list(iris.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    print("Amostras:", X.shape[0], "| Treino:", len(X_train), "| Teste:", len(X_test))

    resultados_manual = {}
    fig_manual, axes_manual = plt.subplots(2, 2, figsize=(9, 8))
    for idx, k in enumerate(K_VALUES):
        y_pred_m = knn_prever_manual(X_train, y_train, X_test, k)
        resultados_manual[k] = avaliar_classificador("KNN manual", y_test, y_pred_m, k, target_names)
        plot_matriz_confusao(
            resultados_manual[k]["confusion_matrix"],
            f"Manual — k={k}",
            axes_manual.ravel()[idx],
            target_names,
        )
    fig_manual.tight_layout()
    fig_manual.savefig("matrizes_confusao_manual.png", dpi=150, bbox_inches="tight")
    plt.close(fig_manual)

    print("\n--- Taxas de acurácia (manual) ---")
    for k in K_VALUES:
        print(f"  k={k}: {resultados_manual[k]['accuracy']:.4f}")

    resultados_sklearn = {}
    fig_sk, axes_sk = plt.subplots(2, 2, figsize=(9, 8))
    for idx, k in enumerate(K_VALUES):
        clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        clf.fit(X_train, y_train)
        y_pred_s = clf.predict(X_test)
        resultados_sklearn[k] = avaliar_classificador("KNN sklearn", y_test, y_pred_s, k, target_names)
        plot_matriz_confusao(
            resultados_sklearn[k]["confusion_matrix"],
            f"Sklearn — k={k}",
            axes_sk.ravel()[idx],
            target_names,
        )
    fig_sk.tight_layout()
    fig_sk.savefig("matrizes_confusao_sklearn.png", dpi=150, bbox_inches="tight")
    plt.close(fig_sk)

    linhas = []
    for k in K_VALUES:
        rm, rs = resultados_manual[k], resultados_sklearn[k]
        t_m, mem_m = medir_tempo_memoria_prever_manual(X_train, y_train, X_test, k)
        t_s, mem_s = medir_tempo_memoria_prever_sklearn(X_train, y_train, X_test, k)
        linhas.append(
            {
                "k": k,
                "acc_manual": rm["accuracy"],
                "prec_manual": rm["precision_macro"],
                "rec_manual": rm["recall_macro"],
                "acc_sklearn": rs["accuracy"],
                "prec_sklearn": rs["precision_macro"],
                "rec_sklearn": rs["recall_macro"],
                "tempo_s_manual": t_m,
                "tempo_s_sklearn": t_s,
                "mem_peak_kb_manual": mem_m / 1024,
                "mem_peak_kb_sklearn": mem_s / 1024,
            }
        )

    df_comp = pd.DataFrame(linhas)
    pd.set_option("display.float_format", lambda v: f"{v:.6f}")
    print("\n--- Tabela comparativa ---")
    print(df_comp)

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(K_VALUES))
    w = 0.35
    ax.bar(x - w / 2, df_comp["acc_manual"], width=w, label="Manual")
    ax.bar(x + w / 2, df_comp["acc_sklearn"], width=w, label="Sklearn")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in K_VALUES])
    ax.set_xlabel("k")
    ax.set_ylabel("Acurácia (teste)")
    ax.set_title("Comparação de acurácia: KNN manual vs. sklearn")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig("comparacao_acuracia.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    gerar_relatorio_pdf(df_comp, "relatorio.pdf")
    print("\nArquivos gerados: matrizes_confusao_manual.png, matrizes_confusao_sklearn.png, comparacao_acuracia.png, relatorio.pdf")


if __name__ == "__main__":
    main()
