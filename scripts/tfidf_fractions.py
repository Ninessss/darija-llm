"""
Baseline sans LLM sur les mêmes fractions du train que scripts/finetune_classif.py :
TF-IDF sur n-grammes de caractères (2 à 5, max 20 000) + régression logistique.

Même données, même tirage des fractions (mêmes seeds, mêmes phrases), même test de 792 phrases,
même format de CSV : la courbe s'ajoute directement aux graphiques de plot_courbes_apprentissage.py.
Le TF-IDF est ajusté sur la fraction de train utilisée seulement (pas de fuite).
L'hyperparamètre C (force de la régularisation) est choisi sur la validation, comme le learning rate
des autres modèles : il est écrit dans la colonne lr.

Les FLOPs sont une ESTIMATION (un modèle linéaire creux) :
  inférence  = 2 x (n-grammes non nuls de la phrase) x 4 classes
  entraînement = 3 x inférence x phrases x itérations du solveur

Exemple (depuis la racine du dépôt) :
  python scripts/tfidf_fractions.py --data did.parquet
"""
import argparse, os, sys, time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune_classif import (CLASSES, charger_madar, cle_run, commit_git, ecrire_ligne,  # noqa: E402
                              runs_deja_faits, tirer_fraction)


def lire_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--Cs", nargs="+", type=float, default=[0.1, 1.0, 10.0, 100.0])
    p.add_argument("--out", default="results/finetune_results.csv")
    p.add_argument("--text_col", default="text")
    p.add_argument("--label_col", default="dialect")
    return p.parse_args()


if __name__ == "__main__":
    a = lire_args()
    train, val, test = charger_madar(a.data, a.text_col, a.label_col)
    commit = commit_git()
    deja = runs_deja_faits(a.out)     # reprise : on saute les runs déjà dans le CSV
    for f in a.fractions:
        for s in a.seeds:
            Cs = [C for C in a.Cs if cle_run("tfidf-logreg", f, s, C) not in deja]
            if not Cs:
                continue
            idx = tirer_fraction(train[1], f, s)
            Xtr_txt = [train[0][i] for i in idx]
            ytr = [train[1][i] for i in idx]
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=20000, sublinear_tf=True)
            Xtr = vec.fit_transform(Xtr_txt)
            Xva, Xte = vec.transform(val[0]), vec.transform(test[0])
            nnz_par_phrase = Xte.nnz / Xte.shape[0]
            for C in Cs:
                t0 = time.time()
                clf = LogisticRegression(C=C, max_iter=2000, random_state=s)
                clf.fit(Xtr, ytr)
                val_acc = accuracy_score(val[1], clf.predict(Xva))
                pred = clf.predict(Xte)
                acc, f1 = accuracy_score(test[1], pred), f1_score(test[1], pred, average="macro")
                n_iter = int(np.max(clf.n_iter_))
                flops_inf = 2 * nnz_par_phrase * len(CLASSES)
                flops_train = 3 * 2 * Xtr.nnz * len(CLASSES) * n_iter
                print(f"fraction {f}, seed {s}, C {C} ({len(idx)} phrases) : "
                      f"val {val_acc:.3f}, test {acc:.3f}", flush=True)
                ecrire_ligne(dict(
                    model="tfidf-logreg", tokenizer="char_wb 2-5", pretrain_data="aucun", task="did_madar",
                    train_fraction=f, n_train=len(idx), seed=s, lr=C, epochs=n_iter,
                    val_accuracy=round(val_acc, 4), accuracy=round(acc, 4), f1_macro=round(f1, 4),
                    n_params=Xtr.shape[1] * len(CLASSES) + len(CLASSES),
                    tokens_par_phrase=np.nan,   # pas de tokenizer : non comparable
                    train_flops=flops_train, flops_inference_par_phrase=flops_inf,
                    train_time_s=round(time.time() - t0, 1), git_commit=commit, device="cpu", max_eval="",
                ), a.out)
