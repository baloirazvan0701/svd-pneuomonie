"""Clasificare radiografii toracice (NORMAL / PNEUMONIA) cu SVD."""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASE = ["NORMAL", "PNEUMONIA"]
L = 128  # latura imaginii redimensionate
KS = [1, 2, 5, 10, 20, 30, 50, 80, 120]

def incarca(folder):
    """Matrice (L*L, n): fiecare coloana este o imagine, cu pixeli in [0, 1]."""
    cai = sorted(p for p in Path(folder).iterdir()
                 if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not cai:
        raise SystemExit(f"Nu exista imagini in {folder}")
    X = [np.asarray(Image.open(p).convert("L").resize((L, L)), float).ravel() / 255
         for p in cai]
    return np.array(X).T

def antreneaza(A):
    mu = A.mean(axis=1, keepdims=True)
    U, S, _ = np.linalg.svd(A - mu, full_matrices=False)
    return mu, U, S

def reziduuri(X, mu, U, k):
    D = X - mu
    return np.linalg.norm(D - U[:, :k] @ (U[:, :k].T @ D), axis=0)

def prezice(X, modele, k):
    return np.argmin([reziduuri(X, mu, U, k) for mu, U, _ in modele], axis=0)

def evalueaza(seturi, modele, k):
    """Matrice de confuzie: linii = clasa reala, coloane = clasa prezisa."""
    return np.array([np.bincount(prezice(X, modele, k), minlength=2) for X in seturi])

def acuratete_echilibrata(M):
    return float(np.mean(np.diag(M) / M.sum(axis=1)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="data", help="folder cu train/ si test/")
    ap.add_argument("--out", default="rezultate")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    train = [incarca(Path(a.date) / "train" / c) for c in CLASE]
    test = [incarca(Path(a.date) / "test" / c) for c in CLASE]

    # k se alege pe o parte de validare (20% din antrenare), nu pe test
    rng = np.random.default_rng(0)
    fit, val = [], []
    for A in train:
        p = rng.permutation(A.shape[1]); n = A.shape[1] // 5
        val.append(A[:, p[:n]]); fit.append(A[:, p[n:]])
    modele = [antreneaza(A) for A in fit]
    ks = [k for k in KS if k < min(A.shape[1] for A in fit)]
    scoruri = [acuratete_echilibrata(evalueaza(val, modele, k)) for k in ks]
    k = ks[int(np.argmax(scoruri))]

    modele = [antreneaza(A) for A in train]
    M = evalueaza(test, modele, k)
    rez = {"k": k, "n_train": [A.shape[1] for A in train],
           "n_test": [A.shape[1] for A in test], "confuzie": M.tolist(),
           "acuratete": float(np.trace(M) / M.sum()),
           "acuratete_echilibrata": acuratete_echilibrata(M),
           "sensibilitate": float(M[1, 1] / M[1].sum()),
           "specificitate": float(M[0, 0] / M[0].sum())}
    (out / "rezultate.json").write_text(json.dumps(rez, indent=2))
    print(json.dumps(rez, indent=2))

    plt.figure(figsize=(6, 3.5))
    for c, (_, _, S) in zip(CLASE, modele):
        plt.semilogy(S[:-1], label=c)
    plt.xlabel("indice i"); plt.ylabel("valoarea singulară"); plt.legend()
    plt.tight_layout(); plt.savefig(out / "valori_singulare.png", dpi=150); plt.close()

    fig, ax = plt.subplots(2, 5, figsize=(8, 3.6))
    for r, (c, (mu, U, _)) in enumerate(zip(CLASE, modele)):
        for j, v in enumerate([mu[:, 0]] + [U[:, i] for i in range(4)]):
            ax[r, j].imshow(v.reshape(L, L), cmap="gray"); ax[r, j].axis("off")
            ax[r, j].set_title(f"{c}: " + ("media" if j == 0 else f"u{j}"), fontsize=8)
    plt.tight_layout(); plt.savefig(out / "imagini_de_baza.png", dpi=150); plt.close()

if __name__ == "__main__":
    main()
