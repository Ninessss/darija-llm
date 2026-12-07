"""Récupère un extrait de Wikipédia en arabe (arabe standard, MSA) pour le pré-entraînement.

Notre corpus ne contient presque pas d'arabe standard ; ce script en ajoute
quelques millions de mots, normalisés avec les mêmes règles que nos données
(notebooks/00b_nettoyage.ipynb).

Source : wikimedia/wikipedia, configuration 20231101.ar (licence CC BY-SA 4.0).
Lecture en flux : rien n'est téléchargé en entier.

Exemple :
    python scripts/fetch_msa_wikipedia.py --out ~/darija-data/msa_wikipedia.parquet --max_words 3000000
"""

import argparse
import hashlib
import re
import unicodedata

import pandas as pd

RULES = [
    (r"<[^>]+>|&[a-z]+;", " "),
    (r"https?://\S+|www\.\S+", " "),
    (r"\S+@\S+\.\S+", " "),
    ("[ً-ٰٟۖ-ۭـ]", ""),   # diacritiques + tatweel
    ("[آأإٱ]", "ا"),                                      # variantes de l'alef
    (r"([^\W\d_])\1{2,}", r"\1\1"),                       # lettres répétées
]
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍⃣]")
ARABE = re.compile(r"[؀-ۿ]")
LATIN = re.compile(r"[A-Za-z]")


def normaliser(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).lower()
    for pat, rep in RULES:
        t = re.sub(pat, rep, t)
    t = EMOJI.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--max_words", type=int, default=3_000_000)
    p.add_argument("--min_words", type=int, default=8, help="paragraphes plus courts ignorés")
    p.add_argument("--max_par_words", type=int, default=300, help="paragraphes plus longs coupés")
    p.add_argument("--config", default="20231101.ar")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    a = args()
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", a.config, split="train", streaming=True)
    ds = ds.shuffle(seed=a.seed, buffer_size=10_000)
    lignes, total, articles = [], 0, 0
    for art in ds:
        articles += 1
        for par in art["text"].split("\n"):
            t = normaliser(par)
            mots = t.split()
            if len(mots) < a.min_words:
                continue
            n_ar, n_lat = len(ARABE.findall(t)), len(LATIN.findall(t))
            if n_ar < 0.8 * (n_ar + n_lat):
                continue
            for i in range(0, len(mots), a.max_par_words):
                morceau = mots[i:i + a.max_par_words]
                if len(morceau) < a.min_words:
                    continue
                txt = " ".join(morceau)
                lignes.append({"id": hashlib.sha1(txt.encode()).hexdigest()[:12], "text": txt,
                               "dialect": "MSA", "script": "arab", "dataset": "wikipedia_ar",
                               "split": "train", "n_words": len(morceau)})
                total += len(morceau)
        if total >= a.max_words:
            break
    df = pd.DataFrame(lignes).drop_duplicates("id")
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} paragraphes, {df['n_words'].sum()} mots, depuis {articles} articles → {a.out}")


if __name__ == "__main__":
    main()
