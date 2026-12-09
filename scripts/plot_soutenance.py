"""Figures et tableaux de soutenance (pré-entraînement A/B, tâches 1, 3, 4).

Usage : python plot_soutenance.py --dir resultats --out figures
Entrées (scores uniquement, aucune phrase) :
  finetune_results*.csv (mini-GPT, nouveau lr, Hugging Face, TF-IDF : tous fusionnés),
  translit_results_v2.csv, summary_A.json, summary_B.json, log_A.csv, log_B.csv.
Pour chaque (modèle, fraction), le learning rate (ou C du TF-IDF) est choisi sur la
VALIDATION moyenne des seeds ; le test n'est jamais utilisé pour choisir.
"""
import argparse, glob, json, math, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Palette catégorielle de référence, ordre fixe ; gris pour les repères sans réseau
COUL = {"A": "#257de0", "B": "#f47230", "scratch": "#00b894", "GPT-2": "#6a4ce2",
        "XLM-R": "#d1457f", "DarijaBERT": "#008a17", "TF-IDF": "#666666", "regles": "#666666"}
NOMS = {"A": "A : notre mini-GPT (17 M, tokenizer darija)",
        "B": "B : mini-GPT, tokenizer GPT-2 (30 M)",
        "scratch": "Sans pré-entraînement (17 M)",
        "GPT-2": "GPT-2 (124 M, anglais)",
        "XLM-R": "XLM-R base (278 M, multilingue)",
        "DarijaBERT": "DarijaBERT (147 M, darija marocaine)",
        "TF-IDF": "TF-IDF de caractères (sans réseau)",
        "regles": "Règles écrites à la main"}
HF = {"gpt2": "GPT-2", "hf:gpt2": "GPT-2", "FacebookAI/xlm-roberta-base": "XLM-R",
      "SI2M-Lab/DarijaBERT": "DarijaBERT", "tfidf-logreg": "TF-IDF", "regles": "regles"}
TXT, TXT2, GRILLE = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRILLE, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
PCT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)


def cle(model):
    if model.startswith("minigpt-scratch"):
        return "scratch"
    if "pretrain_A" in model:
        return "A"
    if "pretrain_B" in model:
        return "B"
    return HF.get(model, model)


def style(ax, titre, sous_titre):
    ax.grid(axis="y", color=GRILLE, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(titre, loc="left", fontsize=13, color=TXT, fontweight="bold", pad=22)
    ax.text(0, 1.02, sous_titre, transform=ax.transAxes, fontsize=9.5, color=TXT2)


def charger(dossier):
    fichiers = sorted(glob.glob(os.path.join(dossier, "finetune_results*.csv")))
    d = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)
    d = d.drop_duplicates(["model", "task", "train_fraction", "seed", "lr"], keep="last")
    d["k"] = d.model.map(cle)
    return d


def meilleur_lr(g):
    a = (g.groupby(["k", "train_fraction", "lr"])
           .agg(val=("val_accuracy", "mean"), acc=("accuracy", "mean"), sd=("accuracy", "std"),
                f1=("f1_macro", "mean"), n=("seed", "count"), n_train=("n_train", "first"),
                flops=("train_flops", "mean"), fi=("flops_inference_par_phrase", "first"),
                tok=("tokens_par_phrase", "first"), params=("n_params", "first"))
           .reset_index())
    return a.loc[a.groupby(["k", "train_fraction"]).val.idxmax()].sort_values(["k", "train_fraction"])


def courbe(ax, best, k, x="n_train", bande=True, pointille=False):
    s = best[best.k == k].sort_values(x)
    if s.empty:
        return
    if bande:
        sd = s.sd.fillna(0)
        ax.fill_between(s[x], s.acc - sd, s.acc + sd, color=COUL[k], alpha=0.12, lw=0)
    ax.plot(s[x], s.acc, color=COUL[k], lw=2.6 if k == "A" else 2, ls="--" if pointille else "-",
            marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5, label=NOMS[k],
            zorder=5 if k == "A" else 3)


def axe_donnees(ax, best):
    ax.set_xscale("log")
    xt = sorted(best.n_train.unique())
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{x:,}".replace(",", " ") for x in xt])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Phrases annotées pour le fine-tuning (échelle log)")
    ax.set_ylabel("Accuracy sur le test")
    ax.yaxis.set_major_formatter(PCT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=".")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = lambda f: os.path.join(a.dir, f)
    O = lambda f: os.path.join(a.out, f)

    # ---------- 1. Pré-entraînement A vs B ----------
    sA, sB = (json.load(open(D(f))) for f in ["summary_A.json", "summary_B.json"])
    lA, lB = (pd.read_csv(D(f)) for f in ["log_A.csv", "log_B.csv"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for k, s, l in [("A", sA, lA), ("B", sB, lB)]:
        l = l.dropna(subset=["val_loss"])
        l = l[l.step > 0]
        bpc = l.val_loss / math.log(2) / s["val"]["caracteres_par_token"]
        ax1.plot(l.flops, bpc, color=COUL[k], lw=2, label=NOMS[k] if k == "A" else "B : mini-GPT, tokenizer GPT-2")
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
    fig.savefig(O("fig1_pretrain_A_vs_B.png"))
    plt.close(fig)

    d = charger(a.dir)
    sous = "Moyenne de 3 seeds (bande = ± écart-type) ; learning rate choisi sur la validation."
    tables = {}

    # ---------- 2a. MADAR : ablations ----------
    bM = meilleur_lr(d[d.task == "did_madar"])
    tables["did_madar"] = bM
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for k in ["A", "B", "scratch"]:
        courbe(ax, bM, k)
    axe_donnees(ax, bM[bM.k.isin(["A"])])
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    style(ax, "Tâche 1 (MADAR) : ce qu'apportent le pré-entraînement et le tokenizer", sous)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5, labelcolor=TXT)
    fig.savefig(O("fig2_tache1_madar.png"))
    plt.close(fig)

    # ---------- 2b. MADAR : la thèse (open-source, TF-IDF, données et FLOPs) ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    for k in ["DarijaBERT", "XLM-R", "GPT-2", "A"]:
        courbe(ax1, bM, k)
    courbe(ax1, bM, "TF-IDF", bande=False, pointille=True)
    axe_donnees(ax1, bM[bM.k == "A"])
    ax1.set_ylim(0.3, 0.92)
    style(ax1, "Accuracy selon les données annotées", sous)
    for k in ["DarijaBERT", "XLM-R", "GPT-2", "A"]:
        courbe(ax2, bM, k, x="flops", bande=False)
    ax2.set_xscale("log")
    ax2.set_xlabel("FLOPs de fine-tuning (échelle log)")
    ax2.set_ylabel("Accuracy sur le test")
    ax2.yaxis.set_major_formatter(PCT)
    ax2.set_ylim(0.3, 0.92)
    style(ax2, "Accuracy selon le calcul de fine-tuning",
          "Chaque point = une fraction (1 % → 100 %). Plus à gauche = moins de calcul.")
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.5, labelcolor=TXT,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(O("fig2b_tache1_open_source.png"))
    plt.close(fig)

    # ---------- 3. Sentiment ----------
    gS = d[d.task == "sentiment_arabizi"]
    if not gS.empty:
        bS = meilleur_lr(gS)
        tables["sentiment_arabizi"] = bS
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for k in ["A", "B", "scratch", "GPT-2", "XLM-R", "DarijaBERT"]:
            courbe(ax, bS, k)
        axe_donnees(ax, bS[bS.k == "A"])
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
        style(ax, "Tâche 3 : sentiment en arabizi (positif / négatif)", sous)
        ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=TXT)
        fig.savefig(O("fig3_tache3_sentiment.png"))
        plt.close(fig)

    # ---------- 4. Translittération ----------
    t = pd.read_csv(D("translit_results_v2.csv"))
    t["k"] = t.model.map(cle)
    reg = t[t.k == "regles"].iloc[0]
    tt = (t[t.k != "regles"].groupby(["k", "train_fraction"])
            .agg(cer=("cer", "mean"), wer=("wer", "mean"), exact=("exact", "mean"), es=("exact", "std"),
                 n_train=("n_train", "first"), n=("seed", "count"), flops=("train_flops", "mean"),
                 params=("n_params", "first"))
            .reset_index())
    ordre = [k for k in ["A", "B", "scratch", "GPT-2"] if k in set(tt.k)]
    fracs = sorted(tt.train_fraction.unique())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w = 0.8 / len(ordre)
    for i, k in enumerate(ordre):
        s = tt[tt.k == k].set_index("train_fraction").reindex(fracs)
        xs = [j + (i - (len(ordre) - 1) / 2) * w for j in range(len(fracs))]
        ax.bar(xs, s.exact, width=w - 0.03, color=COUL[k],
               yerr=s.es.fillna(0), error_kw={"ecolor": TXT2, "lw": 1, "capsize": 3},
               label=NOMS[k] + (" — 1 seed" if k == "GPT-2" else ""))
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
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 0.62)
    style(ax, "Tâche 4 : arabizi → écriture arabe (DODa)",
          "Moyenne de 3 seeds (barre = ± écart-type) ; GPT-2 : 1 seed, 4 époques à 100 %.")
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=TXT)
    fig.savefig(O("fig4_tache4_translit.png"))
    plt.close(fig)

    # ---------- Tableau récapitulatif ----------
    lignes = []
    for tache, best in tables.items():
        for _, r in best.iterrows():
            lignes.append({"tache": tache, "modele": r.k, "fraction": r.train_fraction,
                           "n_train": int(r.n_train), "lr_ou_C": r.lr, "accuracy": round(r.acc, 4),
                           "ecart_type": round(r.sd, 4) if pd.notna(r.sd) else None,
                           "f1_macro": round(r.f1, 4), "seeds": int(r.n), "params": r.params,
                           "flops_finetune": f"{r.flops:.2e}", "flops_inference_phrase": f"{r.fi:.2e}",
                           "tokens_par_phrase": r.tok})
    for _, r in tt.iterrows():
        lignes.append({"tache": "translit_arabizi", "modele": r.k, "fraction": r.train_fraction,
                       "n_train": int(r.n_train), "cer": round(r.cer, 4), "wer": round(r.wer, 4),
                       "exact": round(r.exact, 4), "seeds": int(r.n), "params": r.params,
                       "flops_finetune": f"{r.flops:.2e}"})
    lignes.append({"tache": "translit_arabizi", "modele": "regles", "cer": reg.cer, "wer": reg.wer,
                   "exact": reg.exact})
    pd.DataFrame(lignes).to_csv(O("tableau_resultats.csv"), index=False)
    print("Figures et tableau écrits dans", a.out)


if __name__ == "__main__":
    main()
