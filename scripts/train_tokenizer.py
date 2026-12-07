"""Réentraîne notre BPE sur le corpus de pré-entraînement multi-dialectes (même recette que l'Expérience 2).

Recette de l'Exp. 2 (notebooks/02_tokenizer_bpe.ipynb) : BPE byte-level, normalisation NFC,
pré-tokeniseur « chiffres-mots » (les chiffres de l'arabizi restent collés aux lettres : « m3ak » est un mot),
tokens spéciaux <|endoftext|> et <pad>, min_frequency 2.

Le tokenizer apprend sur un échantillon ÉQUILIBRÉ : autant de mots par dialecte (plafonné par le plus petit),
pris dans le split train du corpus, sans les copies ajoutées par --upsample.

Exemple :
    python scripts/train_tokenizer.py --data ~/darija-data/pretrain_multi.parquet \\
        --vocab 16000 --out tokenizers/darija-bpe-16k-multi

Affiche ensuite la fertilité (tokens par mot) par dialecte et par écriture sur la val du corpus,
à comparer avec le tokenizer de GPT-2.
"""

import argparse
import os

import numpy as np
import pandas as pd
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

SPECIAL = ["<|endoftext|>", "<pad>"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="corpus produit par build_pretrain_corpus.py")
    p.add_argument("--vocab", type=int, default=16000)
    p.add_argument("--out", required=True, help="dossier de sortie, ex. tokenizers/darija-bpe-16k-multi")
    p.add_argument("--max_words_per_dialect", type=int, default=None,
                   help="plafond de mots par dialecte (par défaut : celui du plus petit dialecte)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def train_bpe(texts, vocab_size):
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    words = pre_tokenizers.Split(Regex(r" ?[\p{L}\p{M}\p{N}]+| ?[^\s\p{L}\p{M}\p{N}]+|\s+"), behavior="isolated")
    tok.pre_tokenizer = pre_tokenizers.Sequence([words, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(texts, trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<pad>")


def fertility(tok, texts):
    n_tok = sum(len(x) for x in tok(list(texts), add_special_tokens=False)["input_ids"])
    n_words = sum(len(t.split()) for t in texts)
    return n_tok / max(n_words, 1)


def main():
    a = parse_args()
    df = pd.read_parquet(a.data, columns=["text", "dialect", "script", "split", "copie"])
    train = df[(df["split"] == "train") & (df["copie"] == 0)].sample(frac=1, random_state=a.seed)
    train = train.assign(mots=train["text"].str.split().str.len())
    per_dialect = train.groupby("dialect")["mots"].sum()
    cap = a.max_words_per_dialect or int(per_dialect.min())
    sample = pd.concat([g[g["mots"].cumsum() <= cap] for _, g in train.groupby("dialect")])
    print("Mots disponibles par dialecte :", per_dialect.to_dict())
    print(f"Échantillon équilibré : {cap:,} mots max par dialecte ->",
          sample.groupby("dialect")["mots"].sum().to_dict())

    tok = train_bpe(sample["text"].tolist(), a.vocab)
    os.makedirs(a.out, exist_ok=True)
    tok.save_pretrained(a.out)
    print(f"Tokenizer enregistré dans {a.out} ({len(tok)} tokens)")

    # ------------------------------------------------------------ fertilité sur la val du corpus
    val = df[df["split"] == "val"]
    try:
        gpt2 = AutoTokenizer.from_pretrained("gpt2")
    except Exception as e:                     # pas d'accès à Hugging Face : on compare seulement entre dialectes
        print(f"(tokenizer GPT-2 indisponible : {type(e).__name__}) ")
        gpt2 = None
    rows = []
    for (d, s), g in val.groupby(["dialect", "script"]):
        if len(g) < 5:
            continue
        rows.append({"dialect": d, "ecriture": s, "phrases": len(g),
                     "nous": round(fertility(tok, g["text"]), 2),
                     "gpt2": round(fertility(gpt2, g["text"]), 2) if gpt2 else None})
    print("\nFertilité (tokens par mot) sur la val du corpus :")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
