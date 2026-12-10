#!/usr/bin/env bash
set -e

EMAIL="saidamanie2002@gmail.com"

echo "[1/5] Attente des évaluations éventuellement déjà en cours..."
while pgrep -f "eval_.*prompting.py" > /dev/null; do
  sleep 30
done

echo "[2/5] Évaluation test Mini-GPT (GPU 1)..."
for cond in zs fs cot; do
  CUDA_VISIBLE_DEVICES=1 python scripts/eval_minigpt_prompting.py \
    --checkpoint model.pt \
    --condition "$cond" \
    --split test
done

echo "[3/5] Évaluation test des 4 modèles Hugging Face (GPU 0 et 1)..."
for model in qwen llama gemma atlas; do
  for cond in zs fs cot; do
    CUDA_VISIBLE_DEVICES=0,1 python scripts/eval_madar_prompting.py \
      --model "$model" \
      --condition "$cond" \
      --split test
  done
done

echo "[4/5] Vérification du nombre de lignes (792 attendues par fichier)..."
wc -l runs/madar-dialect-cot-v1/test/*/*/predictions.jsonl

echo "[5/5] Calcul des métriques et export CSV..."
python scripts/compute_madar_metrics.py \
  --split test \
  --output-csv results/exp5_madar_cot.csv

# Tentative d'envoi par mail (fonctionne uniquement si le serveur autorise SMTP/mail)
if command -v mail > /dev/null 2>&1; then
  echo "Évaluation MADAR terminée. Voir le fichier CSV en pièce jointe." | \
    mail -s "[MADAR CoT] Résultats exp5 terminés" -a results/exp5_madar_cot.csv "$EMAIL" || true
fi

echo "=== PIPELINE COMPLET TERMINÉ ==="
