# TP01 - KNN | GCC 128
# Guilherme Resende Mendes da Silva, Gabriel Andrade Carvalho

import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

SEED = 42
ks = [1, 3, 5, 7]


def distancia_euclidiana(X_treino, x):
    d = X_treino - x
    return np.sqrt(np.sum(d * d, axis=1))


def knn_manual(X_treino, y_treino, X_teste, k):
    pred = np.zeros(len(X_teste), dtype=int)
    for i in range(len(X_teste)):
        x = X_teste[i]
        dists = distancia_euclidiana(X_treino, x)
        idx = np.argpartition(dists, k - 1)[:k]
        idx = idx[np.argsort(dists[idx])]
        vizinhos = y_treino[idx]
        vals, counts = np.unique(vizinhos, return_counts=True)
        pred[i] = vals[np.argmax(counts)]
    return pred


def medir(y_true, y_hat):
    return {
        "acc": accuracy_score(y_true, y_hat),
        "prec": precision_score(y_true, y_hat, average="macro", zero_division=0),
        "rec": recall_score(y_true, y_hat, average="macro", zero_division=0),
        "cm": confusion_matrix(y_true, y_hat),
    }


def imprimir_resultado(nome, k, r):
    print("\n=== %s | k=%d ===" % (nome, k))
    print("Acurácia:", round(r["acc"], 4), "| Precisão macro:", round(r["prec"], 4), "| Revocação macro:", round(r["rec"], 4))
    print("Matriz de confusão:")
    print(r["cm"])


def plot_cm(cm, titulo, ax, labels):
    ax.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.colorbar(ax.images[0], ax=ax, fraction=0.046)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_ylabel("verdadeiro")
    ax.set_xlabel("predito")
    ax.set_title(titulo)
    n = cm.max() if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cor = "white" if cm[i, j] > n / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=cor)


def comparacao():
    iris = load_iris()
    X = iris.data.astype(float)
    y = iris.target
    nomes = list(iris.target_names)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    manual = {}
    for k in ks:
        yhat = knn_manual(Xtr, ytr, Xte, k)
        manual[k] = medir(yte, yhat)

    lib = {}
    for k in ks:
        clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        clf.fit(Xtr, ytr)
        yhat = clf.predict(Xte)
        lib[k] = medir(yte, yhat)

    rows = []
    for k in ks:
        a, b = manual[k], lib[k]
        rows.append(
            {
                "k": k,
                "acc_manual": a["acc"],
                "prec_manual": a["prec"],
                "rec_manual": a["rec"],
                "acc_sklearn": b["acc"],
                "prec_sklearn": b["prec"],
                "rec_sklearn": b["rec"],
            }
        )
    df = pd.DataFrame(rows)
    return df, manual, lib, nomes, (Xtr, Xte, ytr, yte)


def main():
    df, manual, lib, nomes, split = comparacao()
    Xtr, Xte, ytr, yte = split
    print("Treino:", len(Xtr), "Teste:", len(Xte))

    for k in ks:
        imprimir_resultado("KNN manual", k, manual[k])

    fig1, axs1 = plt.subplots(2, 2, figsize=(9, 8))
    axs1 = axs1.flatten()
    for i, k in enumerate(ks):
        plot_cm(manual[k]["cm"], "manual k=%d" % k, axs1[i], nomes)
    fig1.tight_layout()
    plt.close(fig1)

    print("\nAcurácia no teste (manual):")
    for k in ks:
        print("k=%d -> %.4f" % (k, manual[k]["acc"]))

    for k in ks:
        imprimir_resultado("KNN sklearn", k, lib[k])

    fig2, axs2 = plt.subplots(2, 2, figsize=(9, 8))
    axs2 = axs2.flatten()
    for i, k in enumerate(ks):
        plot_cm(lib[k]["cm"], "sklearn k=%d" % k, axs2[i], nomes)
    fig2.tight_layout()
    plt.close(fig2)

    pd.set_option("display.float_format", lambda x: "%.6f" % x)
    print("\nComparação:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
