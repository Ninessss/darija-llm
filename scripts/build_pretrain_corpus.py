"""Construit le corpus de PRÉ-ENTRAÎNEMENT multi-dialectes du mini-GPT (demande du prof : plusieurs dialectes, et le montrer).

Sources (toutes dans data/processed/, figées le 24/11) :
    MA : lm.parquet (Atlaset authentique + DarijaBridge), split train, plafonné à --cap_ma_words mots ;
    DZ, TN : textes du split train de sentiment.parquet, fakenews.parquet et did_sources.parquet
             (écriture arabe ET arabizi), SANS leurs labels, répétés --upsample fois pour peser davantage.
    MSA : aucun (le seul MSA disponible est dans MADAR et FLORES+, réservés à l'évaluation).

Exclusions (garanties, vérifiées à la fin) :
    - tout MADAR (did.parquet, tous splits) et tout parallel_eval.parquet (FLORES+ et MADAR aligné) ;
    - toute phrase présente dans le val ou le test d'une tâche (did, did_sources, sentiment, fakenews) ;
    - avec --strict : aussi les phrases du train des tâches de classification (il ne reste alors presque
      plus de tunisien ni d'arabizi).

Exemple :
    python scripts/build_pretrain_corpus.py --processed ~/darija-data --out ~/darija-data/pretrain_multi.parquet

Sorties :
    --out (parquet, hors Git)       : id, text, dialect, script, source, split (train/val/test), copie
    results/pretrain_composition.csv : composition par dialecte et par écriture (chiffres uniquement)
    results/figures/pretrain_composition.png
"""

import argparse
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
COLS = ["id", "text", "dialect", "script", "split", "dataset"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed", required=True, help="dossier contenant les fichiers de data/processed/")
    p.add_argument("--out", required=True, help="parquet de sortie (ne jamais le mettre sur Git)")
    p.add_argument("--cap_ma_words", type=int, default=30_000_000, help="plafond de mots marocains")
    p.add_argument("--upsample", type=int, default=4, help="nombre de copies des textes DZ et TN dans le train")
    p.add_argument("--val_frac", type=float, default=0.01, help="part gardée pour la val et pour le test du pré-entraînement")
    p.add_argument("--strict", action="store_true", help="exclut aussi le train des tâches de classification")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--results_dir", default=os.path.join(ROOT, "results"))
    return p.parse_args()


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def read(processed, name, columns=None):
    path = os.path.join(processed, name)
    if not os.path.exists(path):
        print(f"  (absent : {name})")
        return None
    df = pd.read_parquet(path, columns=columns)
    print(f"  {name:28s} {len(df):>9,} lignes")
    return df


def main():
    a = parse_args()
    rng = np.random.default_rng(a.seed)
    print("Lecture des fichiers :")
    lm = read(a.processed, "lm.parquet", COLS)
    tasks = {n: read(a.processed, f"{n}.parquet", COLS)
             for n in ["sentiment", "fakenews", "did_sources"]}
    did = read(a.processed, "did.parquet", ["text"])
    par = read(a.processed, "parallel_eval.parquet", ["text"])
    if lm is None or did is None:
        raise SystemExit("lm.parquet et did.parquet sont indispensables.")

    # ------------------------------------------------------------ textes interdits
    banned = set(did["text"].map(norm))
    if par is not None:
        banned |= set(par["text"].map(norm))
    for n, df in tasks.items():
        if df is None:
            continue
        held = df[df["split"] != "train"] if not a.strict else df
        banned |= set(held["text"].map(norm))
    print(f"Textes interdits (MADAR, FLORES+, val/test des tâches{', train des tâches' if a.strict else ''}) : {len(banned):,}")

    # ------------------------------------------------------------ marocain (plafonné)
    ma = lm[(lm["split"] == "train") & (lm["dialect"] == "MA")].copy()
    ma["source"] = "lm:" + ma["dataset"].astype(str)
    ma = ma.sample(frac=1, random_state=a.seed)
    words = ma["text"].str.split().str.len().cumsum()
    ma = ma[words <= a.cap_ma_words]

    # ------------------------------------------------------------ algérien et tunisien (tâches, split train)
    parts = [ma]
    for n, df in tasks.items():
        if df is None or a.strict:
            continue
        d = df[(df["split"] == "train") & (df["dialect"].isin(["DZ", "TN"]))].copy()
        d["source"] = n + ":" + d["dataset"].astype(str)
        parts.append(d)
    corpus = pd.concat(parts, ignore_index=True)
    corpus["text"] = corpus["text"].map(norm)
    corpus = corpus[corpus["text"] != ""]
    n0 = len(corpus)
    corpus = corpus[~corpus["text"].isin(banned)]
    n_banned = n0 - len(corpus)
    corpus = corpus.drop_duplicates("text").reset_index(drop=True)
    print(f"Retirés car interdits : {n_banned:,} | après dédoublonnage : {len(corpus):,} textes")

    # ------------------------------------------------------------ split du pré-entraînement (avant répétition)
    u = rng.random(len(corpus))
    corpus["split"] = np.where(u < a.val_frac, "val", np.where(u < 2 * a.val_frac, "test", "train"))
    corpus["copie"] = 0
    minor = corpus[(corpus["split"] == "train") & corpus["dialect"].isin(["DZ", "TN"])]
    copies = [minor.assign(copie=k) for k in range(1, max(1, a.upsample))]
    full = pd.concat([corpus] + copies, ignore_index=True).sample(frac=1, random_state=a.seed)
    full = full[["id", "text", "dialect", "script", "source", "split", "copie"]].reset_index(drop=True)

    # ------------------------------------------------------------ vérification finale des exclusions
    assert not full["text"].isin(banned).any(), "une phrase interdite est dans le corpus"
    assert full.loc[full["split"] == "train", "text"].isin(
        set(full.loc[full["split"] != "train", "text"])).sum() == 0, "fuite entre train et val/test du pré-entraînement"

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    full.to_parquet(a.out, index=False)
    print(f"Corpus écrit : {a.out} ({len(full):,} lignes)")

    # ------------------------------------------------------------ composition (le prof veut la voir)
    full["mots"] = full["text"].str.split().str.len()
    comp = (full[full["split"] == "train"]
            .assign(ecriture=lambda d: d["script"].map({"arab": "arabe", "latin": "arabizi"}).fillna("mixte/autre"))
            .groupby(["dialect", "ecriture"])
            .agg(textes=("text", "size"),
                 textes_uniques=("copie", lambda c: int((c == 0).sum())),
                 mots=("mots", "sum"))
            .reset_index())
    comp["part_des_mots"] = (comp["mots"] / comp["mots"].sum()).round(4)
    os.makedirs(os.path.join(a.results_dir, "figures"), exist_ok=True)
    comp.to_csv(os.path.join(a.results_dir, "pretrain_composition.csv"), index=False)
    print("\nComposition du train de pré-entraînement (après répétition de DZ et TN) :")
    print(comp.to_string(index=False))
    print(f"\nVal : {(full.split == 'val').sum():,} textes | test : {(full.split == 'test').sum():,} textes")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    piv = comp.pivot_table(index="dialect", columns="ecriture", values="mots", aggfunc="sum").fillna(0) / 1e6
    piv = piv.reindex([d for d in ["MA", "DZ", "TN", "MSA"] if d in piv.index])
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"arabe": "#4C78A8", "arabizi": "#F58518", "mixte/autre": "#BAB0AC"}
    cols = [c for c in ["arabe", "arabizi", "mixte/autre"] if c in piv.columns]
    x, w = np.arange(len(piv)), 0.8 / max(1, len(cols))
    for k, col in enumerate(cols):            # barres côte à côte : lisibles en échelle log
        vals = piv[col].values
        ax.bar(x + (k - (len(cols) - 1) / 2) * w, np.where(vals > 0, vals, np.nan), w, label=col, color=colors[col])
        for xi, v in zip(x + (k - (len(cols) - 1) / 2) * w, vals):
            if v > 0:
                ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, piv.index)
    ax.set_yscale("log")
    ax.set_ylim(bottom=piv[piv > 0].min().min() / 3)
    ax.set_ylabel("millions de mots (échelle log)")
    ax.set_title(f"Corpus de pré-entraînement : mots par dialecte et écriture\n"
                 f"(DZ et TN répétés {a.upsample} fois ; pas de MSA : réservé à l'évaluation)")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(a.results_dir, "figures", "pretrain_composition.png")
    fig.savefig(out, dpi=150)
    print("Figure :", out)


if __name__ == "__main__":
    main()
