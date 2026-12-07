"""
Graphiques du fine-tuning commun (sortie de scripts/finetune_classif.py).

Pour chaque (modèle, fraction du train, seed), on garde le learning rate qui a la meilleure
accuracy de VALIDATION, puis on fait la moyenne et l'écart-type sur les seeds.

Figures produites dans --outdir :
  exp5_accuracy_vs_donnees.png   accuracy test en fonction du nombre de phrases d'entraînement
  exp5_accuracy_vs_flops.png     accuracy test en fonction du calcul d'entraînement (FLOPs)
  exp5_synthese.csv              tableau : paramètres, tokens par phrase, FLOPs, accuracy à 100 %,
                                 données et FLOPs nécessaires pour atteindre --cible

Exemple (depuis la racine du dépôt) :
  python scripts/plot_courbes_apprentissage.py --csv results/finetune_results.csv \\
      --tfidf 0.890 --cible 0.75 \\
      --noms "gpt2=GPT-2 (anglais)" "FacebookAI/xlm-roberta-base=XLM-R (multilingue)"
"""
import argparse, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Palette catégorielle validée (ordre fixe). La couleur suit le MODÈLE, pas son rang :
# un modèle garde la même couleur sur toutes les figures, même si on en retire un.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ORDRE = [  # (motif dans le nom du modèle, emplacement de couleur) ; le premier motif trouvé gagne
    ("minigpt-scratch:", 5),
    ("minigpt:", 0),
    ("gpt2", 1),
    ("xlm-roberta", 2),
    ("darijabert", 3),
    ("dziribert", 4),
    ("tfidf", 6),
]
TEXTE, TEXTE_2, GRILLE = "#191919", "#666666", "#e6e6e6"


def lire_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", nargs="+", default=["results/finetune_results.csv"])
    p.add_argument("--outdir", default="results/figures")
    p.add_argument("--tfidf", type=float, default=None, help="accuracy de la baseline TF-IDF (ligne de référence)")
    p.add_argument("--cible", type=float, default=0.75, help="accuracy cible pour le tableau de synthèse")
    p.add_argument("--noms", nargs="*", default=[], help='noms lisibles : "modele=Nom affiché"')
    p.add_argument("--garder_tests", action="store_true", help="garder aussi les runs faits avec --max_eval")
    p.add_argument("--task", default="did_madar", help="tâche à tracer (did_madar, sentiment_arabizi)")
    return p.parse_args()


def couleur(modele, deja):
    m = modele.lower()
    for motif, slot in ORDRE:
        if motif in m:
            if "minigpt" in motif and "gpt2" in m.split(":", 1)[1]:
                return PALETTE[7] if "scratch" not in motif else PALETTE[5]
            return PALETTE[slot]
    libres = [c for c in PALETTE if c not in deja.values()]
    return libres[0] if libres else "#999999"


def nom_affiche(modele, noms):
    if modele in noms:
        return noms[modele]
    if modele == "tfidf-logreg":
        return "TF-IDF + régression logistique"
    if modele.startswith("minigpt-scratch:"):
        return "Mini-GPT sans pré-entraînement"
    if modele.startswith("minigpt:"):
        return "Mini-GPT (tokenizer GPT-2)" if "gpt2" in modele.split(":", 1)[1] else "Mini-GPT (notre tokenizer)"
    return modele.split("/")[-1]


def preparer(df, garder_tests, task="did_madar"):
    if "task" in df.columns:
        df = df[df["task"].fillna("did_madar") == task]
    if "max_eval" in df.columns and not garder_tests:
        df = df[df["max_eval"].isna() | (df["max_eval"].astype(str).str.strip() == "")]
    # meilleur learning rate selon la VALIDATION, pour chaque (modèle, fraction, seed)
    best = df.loc[df.groupby(["model", "train_fraction", "seed"])["val_accuracy"].idxmax()]
    agg = (best.groupby(["model", "train_fraction"])
               .agg(n_train=("n_train", "first"), acc=("accuracy", "mean"), acc_std=("accuracy", "std"),
                    f1=("f1_macro", "mean"), flops=("train_flops", "mean"), n_seeds=("seed", "nunique"),
                    lr=("lr", lambda s: ", ".join(f"{v:g}" for v in sorted(set(s)))))
               .reset_index().sort_values(["model", "train_fraction"]))
    agg["acc_std"] = agg["acc_std"].fillna(0.0)
    return best, agg


def style_axes(ax, titre, xlabel):
    ax.set_title(titre, loc="left", fontsize=13, color=TEXTE, pad=12)
    ax.set_xlabel(xlabel, color=TEXTE_2)
    ax.set_ylabel("Accuracy sur le test", color=TEXTE_2)
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXTE_2)


def tracer(agg, x, xlabel, titre, chemin, couleurs, noms, tfidf, n_classes=4):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    modeles = list(agg["model"].unique())
    for m in modeles:
        d = agg[agg["model"] == m].sort_values(x)
        c = couleurs[m]
        ax.fill_between(d[x], d["acc"] - d["acc_std"], d["acc"] + d["acc_std"], color=c, alpha=0.15, linewidth=0)
        ax.plot(d[x], d["acc"], color=c, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=nom_affiche(m, noms))
    hasard = 1 / n_classes
    ax.axhline(hasard, color="#999999", linestyle=":", linewidth=1.2)
    ax.annotate(f"hasard ({n_classes} classes)", (1, hasard), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                textcoords="offset points", ha="right", fontsize=9, color=TEXTE_2)
    if tfidf is not None:
        ax.axhline(tfidf, color="#666666", linestyle="--", linewidth=1.2)
        ax.annotate(f"baseline TF-IDF, 100 % du train ({tfidf:.3f})", (1, tfidf), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=9, color=TEXTE_2)
    ax.set_ylim(0, 1)
    style_axes(ax, titre, xlabel)
    if x == "n_train":   # graduations = les vraies tailles de train
        ticks = sorted(agg["n_train"].unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:,}".replace(",", " ") for t in ticks])
        ax.minorticks_off()
    # légende triée comme les courbes à droite (meilleure accuracy finale en haut)
    fin = {nom_affiche(m, noms): agg[agg["model"] == m].sort_values(x)["acc"].iloc[-1] for m in modeles}
    h, l = ax.get_legend_handles_labels()
    ordre = sorted(range(len(l)), key=lambda i: -fin[l[i]])
    ax.legend([h[i] for i in ordre], [l[i] for i in ordre], loc="upper left", frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "Moyenne sur les seeds ; bande = ± 1 écart-type. Learning rate choisi sur la validation.",
             fontsize=8, color=TEXTE_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    print("Figure :", chemin)


def premier_atteignant(d, col, cible):
    ok = d[d["acc"] >= cible].sort_values(col)
    return ok[col].iloc[0] if len(ok) else np.nan


if __name__ == "__main__":
    a = lire_args()
    noms = dict(n.split("=", 1) for n in a.noms)
    df = pd.concat([pd.read_csv(c) for c in a.csv], ignore_index=True)
    best, agg = preparer(df, a.garder_tests, a.task)
    if agg.empty:
        raise SystemExit("Aucun run complet dans le CSV (les runs --max_eval sont ignorés ; --garder_tests pour les voir).")
    os.makedirs(a.outdir, exist_ok=True)

    couleurs = {}
    for m in agg["model"].unique():
        couleurs[m] = couleur(m, couleurs)

    nc = 2 if a.task == "sentiment_arabizi" else 4
    tracer(agg, "n_train", "Phrases d'entraînement (échelle log)",
           "Accuracy en fonction de la quantité de données de fine-tuning",
           os.path.join(a.outdir, f"exp5_{a.task}_accuracy_vs_donnees.png"), couleurs, noms, a.tfidf, nc)
    tracer(agg, "flops", "FLOPs d'entraînement (échelle log)",
           "Accuracy en fonction du calcul de fine-tuning",
           os.path.join(a.outdir, f"exp5_{a.task}_accuracy_vs_flops.png"), couleurs, noms, a.tfidf, nc)

    lignes = []
    for m in agg["model"].unique():
        d = agg[agg["model"] == m]
        r = best[best["model"] == m].iloc[0]
        full = d[d["train_fraction"] == d["train_fraction"].max()].iloc[0]
        lignes.append({
            "modèle": nom_affiche(m, noms),
            "paramètres (M)": round(r["n_params"] / 1e6, 2),
            "tokens par phrase": r["tokens_par_phrase"],
            "GFLOPs inférence par phrase": float(f"{r['flops_inference_par_phrase'] / 1e9:.3g}"),
            "phrases (fraction max)": int(full["n_train"]),
            "accuracy (fraction max)": f"{full['acc']:.3f} ± {full['acc_std']:.3f}",
            f"phrases pour atteindre {a.cible}": premier_atteignant(d, "n_train", a.cible),
            f"FLOPs pour atteindre {a.cible}": premier_atteignant(d, "flops", a.cible),
            "seeds": int(d["n_seeds"].min()),
        })
    synth = pd.DataFrame(lignes)
    chemin = os.path.join(a.outdir, f"exp5_{a.task}_synthese.csv")
    synth.to_csv(chemin, index=False)
    print("Tableau :", chemin)
    print(synth.to_string(index=False))
