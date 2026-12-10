import argparse
import json
from pathlib import Path
import pandas as pd

CLASSES = ["DZ", "MA", "TN", "MSA"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sélectionne 4 exemples few-shot (1 par classe) depuis le train de did.parquet."
    )
    parser.add_argument("--parquet", type=str, default="data/did.parquet", help="Chemin vers did.parquet")
    parser.add_argument("--output", type=str, default="prompts/few_shot_examples.json", help="Fichier JSON de sortie")
    parser.add_argument("--split-col", type=str, default="split", help="Nom de la colonne de split")
    parser.add_argument("--train-value", type=str, default="train", help="Valeur correspondant au split train")
    parser.add_argument("--text-col", type=str, default="text", help="Nom de la colonne contenant la phrase")
    parser.add_argument("--label-col", type=str, default="label", help="Nom de la colonne contenant le dialecte")
    parser.add_argument("--min-words", type=int, default=5, help="Nombre minimal de mots par exemple")
    parser.add_argument("--max-words", type=int, default=20, help="Nombre maximal de mots par exemple")
    parser.add_argument("--seed", type=int, default=42, help="Seed aléatoire pour la reproductibilité")
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_parquet(args.parquet)

    # Vérification des colonnes
    required_cols = {args.split_col, args.text_col, args.label_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Colonnes introuvables : {missing}. Colonnes disponibles dans {args.parquet} : {list(df.columns)}"
        )

    # Filtrage strict sur le split train
    train_df = df[df[args.split_col].astype(str).str.lower() == args.train_value.lower()].copy()
    if train_df.empty:
        raise ValueError(
            f"Aucune ligne pour {args.split_col} == '{args.train_value}'. "
            f"Valeurs disponibles : {df[args.split_col].unique().tolist()}"
        )

    # Nettoyage basique et calcul du nombre de mots
    train_df[args.text_col] = train_df[args.text_col].astype(str).str.strip()
    train_df["word_count"] = train_df[args.text_col].str.split().str.len()

    examples = []
    for dialect in CLASSES:
        subset = train_df[train_df[args.label_col] == dialect]
        if subset.empty:
            raise ValueError(f"Aucun exemple trouvé dans le train pour la classe '{dialect}'.")

        # Filtre sur la longueur pour éviter les phrases bruitées ou d'un seul mot
        filtered = subset[
            (subset["word_count"] >= args.min_words) & (subset["word_count"] <= args.max_words)
        ]
        pool = filtered if not filtered.empty else subset

        row = pool.sample(n=1, random_state=args.seed).iloc[0]
        examples.append(
            {
                "dialect": dialect,
                "text": row[args.text_col],
                "source_index": int(row.name),
            }
        )

    payload = {
        "source_file": args.parquet,
        "split": args.train_value,
        "seed": args.seed,
        "classes": CLASSES,
        "examples": examples,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Fichier généré : {out_path}\n")
    for ex in examples:
        print(f"[{ex['dialect']}] (idx={ex['source_index']}) {ex['text']}")


if __name__ == "__main__":
    main()