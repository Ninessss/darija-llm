"""Vérifie les données avant les calculs sur le GPU : « pas de point bloquant ».

1. Présence et taille des fichiers.
2. Empreinte du test commun MADAR (doit rester « 792 12f738cb »).
3. Composition du corpus de pré-entraînement par dialecte (textes, mots, %),
   avec un graphique en barres.
4. Fuites : aucune phrase du test ou de la validation MADAR (ni d'aucun autre jeu
   d'évaluation) ne doit apparaître dans le corpus de pré-entraînement.

N'affiche JAMAIS de phrase (licence MADAR). Code de sortie 1 si un contrôle échoue.

Exemple (srv-fisati) :
    python scripts/check_data.py --data_dir ~/darija-data \\
        --corpus ~/darija-data/pretrain_multi.parquet --out_dir results/data_checks
"""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dedup import empreintes  # noqa: E402

LOT = 50_000
EMPREINTE_TEST = "12f738cb"
N_TEST = 792
ORDRE = ["DZ", "MA", "TN", "MSA"]
EVALUATION = [
    ("MADAR test", "did", ["test"]),
    ("MADAR val", "did", ["val"]),
    ("sentiment test", "sentiment", ["test"]),
    ("sentiment val", "sentiment", ["val"]),
    ("FLORES+", "parallel_eval", "flores"),
    ("human_eval_real", "human_eval_real", None),
]
AVERTISSEMENT_SEUL = {"human_eval_real"}   # textes témoins : à signaler, pas bloquant


def args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True, help="dossier data/processed")
    p.add_argument("--corpus", required=True, help="corpus de pré-entraînement (parquet)")
    p.add_argument("--out_dir", default="results/data_checks")
    p.add_argument("--required_dialects", default="DZ,MA,TN",
                   help="dialectes obligatoires dans le corpus (MSA facultatif par défaut)")
    return p.parse_args()


def lots(f, cols):
    pf = pq.ParquetFile(f)
    cols = [c for c in cols if c in pf.schema_arrow.names]
    for lot in pf.iter_batches(batch_size=LOT, columns=cols):
        yield lot.to_pandas()


def empreinte_test(ids):
    """md5 des id triés. Plusieurs séparateurs sont essayés car la convention
    exacte n'est pas écrite dans le dépôt ; le séparateur trouvé est affiché."""
    ids = sorted(map(str, ids))
    for nom, sep in [("\\n", "\n"), (",", ","), ("", ""), (" ", " ")]:
        h = hashlib.md5(sep.join(ids).encode()).hexdigest()[:8]
        if h == EMPREINTE_TEST:
            return h, nom
    return hashlib.md5("\n".join(ids).encode()).hexdigest()[:8], None


def main():
    a = args()
    data, out = Path(a.data_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    echecs = []

    # 1. Fichiers
    print("=== 1. Fichiers ===")
    for f in ["did.parquet", "sentiment.parquet", "parallel_eval.parquet", "human_eval_real.parquet"]:
        p = data / f
        if p.exists():
            print(f"  OK  {f:28s} {pq.ParquetFile(p).metadata.num_rows:>9} lignes")
        else:
            print(f"  ABSENT  {f}")
            echecs.append(f"fichier absent : {f}")
    corpus = Path(a.corpus)
    if not corpus.exists():
        print(f"  ABSENT  {corpus}")
        sys.exit(1)
    print(f"  OK  {corpus.name:28s} {pq.ParquetFile(corpus).metadata.num_rows:>9} lignes")

    # 2. Empreinte du test MADAR
    print("\n=== 2. Test commun MADAR ===")
    did = pd.read_parquet(data / "did.parquet", columns=["id", "split"])
    ids = did.loc[did["split"] == "test", "id"]
    h, sep = empreinte_test(ids)
    print(f"  {len(ids)} {h}  (attendu : {N_TEST} {EMPREINTE_TEST})")
    if len(ids) != N_TEST or h != EMPREINTE_TEST:
        echecs.append("le test MADAR a changé")
    elif sep is not None:
        print(f"  (md5 des id triés, séparateur « {sep} »)")

    # 3. Composition du corpus
    print("\n=== 3. Composition du corpus de pré-entraînement ===")
    parts = []
    for df in lots(corpus, ["dialect", "split", "n_words", "script", "text"]):
        if "n_words" not in df.columns:
            df["n_words"] = df["text"].str.split().str.len()
        if "script" not in df.columns:
            df["script"] = "?"
        parts.append(df.groupby(["dialect", "split", "script"], dropna=False)
                     .agg(textes=("n_words", "size"), mots=("n_words", "sum")).reset_index())
    comp = pd.concat(parts).groupby(["dialect", "split", "script"], dropna=False).sum().reset_index()
    comp.to_csv(out / "composition_corpus.csv", index=False)
    par_d = comp.groupby("dialect")[["textes", "mots"]].sum()
    par_d = par_d.reindex([d for d in ORDRE if d in par_d.index] +
                          [d for d in par_d.index if d not in ORDRE])
    par_d["% mots"] = (100 * par_d["mots"] / par_d["mots"].sum()).round(1)
    print(par_d.to_string())
    print("\n  Par écriture (mots) :")
    print(comp.pivot_table(index="dialect", columns="script", values="mots",
                           aggfunc="sum", fill_value=0).to_string())
    requis = a.required_dialects.split(",")
    manquants = [d for d in requis if d not in par_d.index or par_d.loc[d, "mots"] == 0]
    if "copie" in comp.columns or "copie" in pq.ParquetFile(corpus).schema_arrow.names:
        print("  (les textes répétés du corpus sont comptés à chaque copie)")
    if manquants:
        echecs.append(f"dialectes absents du corpus : {manquants}")
    elif par_d["% mots"].max() > 90:
        echecs.append("un dialecte représente plus de 90 % des mots")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5))
        barres = ax.bar(par_d.index, par_d["mots"] / 1e6, color="#4C72B0")
        for b, pct in zip(barres, par_d["% mots"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{pct} %",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("millions de mots")
        ax.set_title("Corpus de pré-entraînement par dialecte")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "composition_corpus.png", dpi=200)
        print(f"\n  Figure : {out / 'composition_corpus.png'}")
    except ImportError:
        print("  (matplotlib absent : pas de figure)")

    # 4. Fuites
    print("\n=== 4. Fuites évaluation → corpus de pré-entraînement ===")
    hs_corpus = set()
    for df in lots(corpus, ["text"]):
        h, ok = empreintes(df["text"])
        hs_corpus.update(h[ok].tolist())
    lignes = []
    for nom, fichier, filtre in EVALUATION:
        f = data / f"{fichier}.parquet"
        if not f.exists():
            continue
        hs = set()
        for df in lots(f, ["text", "split", "dataset"]):
            if isinstance(filtre, list):
                df = df[df["split"].isin(filtre)]
            elif filtre == "flores":
                df = df[df["dataset"].astype(str).str.contains("flores", case=False)]
            h, ok = empreintes(df["text"])
            hs.update(h[ok].tolist())
        n = len(hs & hs_corpus)
        lignes.append({"evaluation": nom, "phrases": len(hs), "dans_le_corpus": n})
        etat = "OK " if n == 0 else ("ATTENTION" if nom in AVERTISSEMENT_SEUL else "FUITE")
        print(f"  {etat:9s} {nom:16s} {n:>6} / {len(hs)}")
        if n and nom not in AVERTISSEMENT_SEUL:
            echecs.append(f"fuite : {nom} ({n} phrases)")
    pd.DataFrame(lignes).to_csv(out / "fuites.csv", index=False)

    print("\n=== Résultat ===")
    if echecs:
        for e in echecs:
            print("  ✗", e)
        sys.exit(1)
    print("  ✓ Tous les contrôles sont passés.")


if __name__ == "__main__":
    main()
