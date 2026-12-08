"""Figures et tableaux de soutenance (Exp. pré-entraînement A/B, tâches 1, 3, 4).

Usage : python plot_soutenance.py --dir resultats_0812 --out figures
Entrées : finetune_results.csv, translit_results_v2.csv, summary_A.json,
          summary_B.json, log_A.csv, log_B.csv (scores uniquement, aucune phrase).
"""
import argparse, json, math, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Palette de référence (slots 1-3 validés tous-pairs) + gris pour la référence
COUL = {"A": "#257de0", "B": "#f47230", "scratch": "#00b894", "regles": "#666666"}
NOMS = {"A": "A : mini-GPT pré-entraîné, tokenizer darija 16k",
        "B": "B : mini-GPT pré-entraîné, tokenizer GPT-2",
        "scratch": "Sans pré-entraînement (même archi que A)",
        "regles": "Règles écrites à la main"}
TXT, TXT2, GRILLE = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRILLE, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def cle(model):
    if model.startswith("minigpt-scratch"):
        return "scratch"
    if "pretrain_A" in model:
        return "A"
    if "pretrain_B" in model:
        return "B"
    if model == "regles":
        return "regles"
    return model


def style(ax, titre, sous_titre):
    ax.grid(axis="y", color=GRILLE, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(titre, loc="left", fontsize=13, color=TXT, fontweight="bold", pad=22)
    ax.text(0, 1.02, sous_titre, transform=ax.transAxes, fontsize=9.5, color=TXT2)


def meilleur_lr(g, metrique_val):
    """Pour chaque (modèle, fraction), garde le lr au meilleur score de VALIDATION moyen."""
    a = (g.groupby(["k", "train_fraction", "lr"])
           .agg(val=(metrique_val, "mean"), acc=("accuracy", "mean"), sd=("accuracy", "std"),
                f1=("f1_macro", "mean"), n=("seed", "count"), n_train=("n_train", "first"),
                flops=("train_flops", "mean"), fi=("flops_inference_par_phrase", "first"),
                tok=("tokens_par_phrase", "first"))
           .reset_index())
    return a.loc[a.groupby(["k", "train_fraction"]).val.idxmax()].sort_values(["k", "train_fraction"])


def fig_classif(best, tache, titre, sous_titre, out):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for k in ["A", "B", "scratch"]:
        s = best[best.k == k]
        if s.empty:
            continue
        sd = s.sd.fillna(0)
        ax.fill_between(s.n_train, s.acc - sd, s.acc + sd, color=COUL[k], alpha=0.15, lw=0)
        ax.plot(s.n_train, s.acc, color=COUL[k], lw=2, marker="o", ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=NOMS[k])
    ax.set_xscale("log")
    ax.set_xlabel("Nombre de phrases annotées pour le fine-tuning (échelle log)")
    ax.set_ylabel("Accuracy sur le test")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05 if tache == "did_madar" else 0.02))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    xt = sorted(best.n_train.unique())
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{x:,}".replace(",", " ") for x in xt])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    style(ax, titre, sous_titre)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5, labelcolor=TXT)
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=".")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = lambda f: os.path.join(a.dir, f)

    # ---------- 1. Pré-entraînement A vs B ----------
    sA, sB = (json.load(open(D(f))) for f in ["summary_A.json", "summary_B.json"])
    lA, lB = (pd.read_csv(D(f)) for f in ["log_A.csv", "log_B.csv"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for k, s, l in [("A", sA, lA), ("B", sB, lB)]:
        l = l.dropna(subset=["val_loss"])
        l = l[l.step > 0]
        bpc = l.val_loss / math.log(2) / s["val"]["caracteres_par_token"]
        ax1.plot(l.flops, bpc, color=COUL[k], lw=2, label=NOMS[k])
        ax1.annotate(f"{s['val']['bpc']:.2f} bpc\n{s['flops_pretrain_mesures']:.2e} FLOPs",
                     (l.flops.iloc[-1], bpc.iloc[-1]), xytext=(6, -2), textcoords="offset points",
                     fontsize=9, color=TXT, va="center")
    ax1.set_xscale("log")
    ax1.set_ylim(1.8, 3.6)
    ax1.set_xlabel("Calcul de pré-entraînement cumulé (FLOPs, échelle log)")
    ax1.set_ylabel("Bits par caractère (validation)  ↓ mieux")
    style(ax1, "Pré-entraînement : A apprend mieux avec moins de calcul",
          "Même architecture, même corpus multi-dialectes, 20 000 pas. Seul le tokenizer change.")
    ax1.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=TXT)
    ax1.set_xlim(right=ax1.get_xlim()[1] * 4)

    dia = ["MA", "DZ", "TN"]
    w = 0.36
    for i, (k, s) in enumerate([("A", sA), ("B", sB)]):
        xs = [j + (i - 0.5) * (w + 0.02) for j in range(3)]
        vals = [s["bpc_test_par_dialecte"][d] for d in dia]
        ax2.bar(xs, vals, width=w, color=COUL[k], label=k)
        for x, v in zip(xs, vals):
            ax2.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=9, color=TXT)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["Maroc", "Algérie", "Tunisie"])
    ax2.set_ylabel("Bits par caractère (test)  ↓ mieux")
    ax2.set_ylim(0, 3.1)
    style(ax2, "Par dialecte", "A est meilleur sur les trois dialectes.")
    ax2.legend(frameon=False, fontsize=9, labelcolor=TXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig1_pretrain_A_vs_B.png"))
    plt.close(fig)

    # ---------- 2 & 3. Classification ----------
    d = pd.read_csv(D("finetune_results.csv"))
    d["k"] = d.model.map(cle)
    tables = {}
    for tache, titre, sous, fn in [
        ("did_madar", "Tâche 1 : identification du dialecte (MADAR, 4 classes)",
         "Moyenne de 3 seeds (bande = ± écart-type), meilleur lr choisi sur la validation.",
         "fig2_tache1_madar.png"),
        ("sentiment_arabizi", "Tâche 3 : sentiment en arabizi (positif / négatif)",
         "Moyenne de 3 seeds (bande = ± écart-type), meilleur lr choisi sur la validation.",
         "fig3_tache3_sentiment.png")]:
        g = d[d.task == tache]
        if g.empty:
            continue
        best = meilleur_lr(g, "val_accuracy")
        tables[tache] = best
        fig_classif(best, tache, titre, sous, os.path.join(a.out, fn))

    # ---------- 4. Translittération ----------
    t = pd.read_csv(D("translit_results_v2.csv"))
    t["k"] = t.model.map(cle)
    reg = t[t.k == "regles"].iloc[0]
    tt = (t[t.k != "regles"].groupby(["k", "train_fraction"])
            .agg(cer=("cer", "mean"), cs=("cer", "std"), wer=("wer", "mean"), exact=("exact", "mean"),
                 es=("exact", "std"), n_train=("n_train", "first"), n=("seed", "count"),
                 flops=("train_flops", "mean"))
            .reset_index())
    ordre = [k for k in ["A", "B", "scratch", "hf:gpt2"] if k in set(tt.k)]
    fracs = sorted(tt.train_fraction.unique())
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    w = 0.8 / len(ordre)
    for i, k in enumerate(ordre):
        s = tt[tt.k == k].set_index("train_fraction").reindex(fracs)
        xs = [j + (i - (len(ordre) - 1) / 2) * w for j in range(len(fracs))]
        ax.bar(xs, s.exact, width=w - 0.03, color=COUL.get(k, "#6a4ce2"),
               yerr=s.es, error_kw={"ecolor": TXT2, "lw": 1, "capsize": 3}, label=NOMS.get(k, k))
        for x, v in zip(xs, s.exact):
            if v > 0.02:
                ax.text(x, v + 0.035, f"{v:.0%}", ha="center", fontsize=9, color=TXT)
    ax.axhline(reg.exact, color=COUL["regles"], ls="--", lw=1.5)
    ax.text(-0.45, reg.exact + 0.012, f"Règles (sans apprentissage) : {reg.exact:.0%}", ha="left",
            fontsize=9, color=TXT2)
    ns = tt.drop_duplicates("train_fraction").set_index("train_fraction").n_train
    ax.set_xticks(range(len(fracs)))
    ax.set_xticklabels([f"{f:.0%} des données\n({int(ns[f]):,} paires)".replace(",", " ") for f in fracs])
    ax.set_ylabel("Phrases entièrement correctes (test)  ↑ mieux")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 0.6)
    style(ax, "Tâche 4 : arabizi → écriture arabe (DODa)",
          "Moyenne de 3 seeds (barre = ± écart-type). GPT-2 (HF) en cours d'entraînement.")
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TXT)
    fig.savefig(os.path.join(a.out, "fig4_tache4_translit.png"))
    plt.close(fig)

    # ---------- Tableau récapitulatif ----------
    lignes = []
    for tache, best in tables.items():
        for _, r in best.iterrows():
            lignes.append({"tache": tache, "modele": r.k, "fraction": r.train_fraction,
                           "n_train": int(r.n_train), "lr": r.lr, "accuracy": round(r.acc, 4),
                           "ecart_type": round(r.sd, 4) if pd.notna(r.sd) else None,
                           "f1_macro": round(r.f1, 4), "seeds": int(r.n),
                           "flops_finetune": f"{r.flops:.2e}", "flops_inference_phrase": f"{r.fi:.2e}",
                           "tokens_par_phrase": r.tok})
    for _, r in tt.iterrows():
        lignes.append({"tache": "translit_arabizi", "modele": r.k, "fraction": r.train_fraction,
                       "n_train": int(r.n_train), "cer": round(r.cer, 4), "wer": round(r.wer, 4),
                       "exact": round(r.exact, 4), "seeds": int(r.n), "flops_finetune": f"{r.flops:.2e}"})
    lignes.append({"tache": "translit_arabizi", "modele": "regles", "cer": reg.cer, "wer": reg.wer,
                   "exact": reg.exact})
    pd.DataFrame(lignes).to_csv(os.path.join(a.out, "tableau_resultats.csv"), index=False)
    print("Figures et tableau écrits dans", a.out)


if __name__ == "__main__":
    main()
