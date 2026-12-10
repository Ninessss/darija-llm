import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

CLASSES = ["DZ", "MA", "TN", "MSA"]
PRED_LABELS = CLASSES + ["INVALID"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calcule les métriques MADAR (accuracy, macro-F1, F1/classe, matrice de confusion, taux d'invalides)."
    )
    parser.add_argument("--runs-root", type=str, default="runs/madar-dialect-cot-v1")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--output-csv", type=str, default="results/exp5_madar_cot.csv")
    parser.add_argument("--save-cm-dir", type=str, default="results/confusion_matrices")
    return parser.parse_args()


def load_predictions(jsonl_path: Path) -> pd.DataFrame:
    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)


def main():
    args = parse_args()
    split_dir = Path(args.runs_root) / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable : {split_dir}")

    cm_dir = Path(args.save_cm_dir) / args.split
    cm_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for preds_path in sorted(split_dir.glob("*/*/predictions.jsonl")):
        condition = preds_path.parent.name
        model = preds_path.parent.parent.name
        meta_path = preds_path.parent / "run_meta.json"

        df = load_predictions(preds_path)
        if df.empty:
            print(f"[SKIP] Fichier vide : {preds_path}")
            continue

        y_true = df["gold"].astype(str).tolist()
        y_pred = df["pred"].astype(str).tolist()
        n_total = len(df)
        n_invalid = sum(p == "INVALID" for p in y_pred)
        invalid_rate = n_invalid / n_total

        acc = accuracy_score(y_true, y_pred)
        f1_per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)

        cm = confusion_matrix(y_true, y_pred, labels=PRED_LABELS)[: len(CLASSES), :]
        cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{p}" for p in PRED_LABELS])
        cm_df.to_csv(cm_dir / f"{model}_{condition}_cm.csv")

        revision = ""
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            revision = meta.get("revision", "")

        mean_latency = round(float(df["latency_s"].mean()), 3) if "latency_s" in df.columns else None

        rows.append(
            {
                "split": args.split,
                "model": model,
                "condition": condition,
                "n_samples": n_total,
                "n_invalid": n_invalid,
                "invalid_rate": round(invalid_rate, 4),
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1, 4),
                "f1_DZ": round(float(f1_per_class[0]), 4),
                "f1_MA": round(float(f1_per_class[1]), 4),
                "f1_TN": round(float(f1_per_class[2]), 4),
                "f1_MSA": round(float(f1_per_class[3]), 4),
                "mean_latency_s": mean_latency,
                "revision": revision,
            }
        )

        print(f"\n=== {model} | {condition} ({args.split}, n={n_total}) ===")
        print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | Invalid: {n_invalid}/{n_total} ({invalid_rate:.2%})")
        print(cm_df.to_string())

    if not rows:
        print("Aucun fichier predictions.jsonl trouvé.")
        return

    res_df = pd.DataFrame(rows).sort_values(by=["model", "condition"]).reset_index(drop=True)

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)

    print(f"\nRésumé agrégé enregistré dans : {out_csv}")
    print(f"Matrices de confusion enregistrées dans : {cm_dir}/")
    print("\nTableau récapitulatif :")
    print(res_df[["model", "condition", "accuracy", "macro_f1", "invalid_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
