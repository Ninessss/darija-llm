#!/usr/bin/env bash
# Lancement de l'expérience 5 (fine-tuning commun sur MADAR) sur srv-fisati.
#
# Usage, depuis la racine du dépôt :
#   bash scripts/run_finetune_all.sh tfidf      # baseline TF-IDF (CPU, quelques minutes)
#   bash scripts/run_finetune_all.sh hf         # GPT-2, XLM-R, DarijaBERT (GPU)
#   bash scripts/run_finetune_all.sh minigpt    # nos mini-GPT (GPU, il faut CKPT_BPE et CKPT_GPT2)
#   bash scripts/run_finetune_all.sh tout       # tout, dans cet ordre
#
# Pour que ça continue après avoir fermé le terminal :
#   nohup bash scripts/run_finetune_all.sh tout > logs/run_tout.out 2>&1 &
# Suivre l'avancement :
#   tail -f logs/*.log        (Ctrl+C pour arrêter de regarder, le calcul continue)
#
# Relancer la même commande après une coupure ne refait pas les runs déjà dans le CSV.
#
# Réglages (à changer en les écrivant devant la commande, par ex. GPU=0 bash scripts/run_finetune_all.sh hf) :
DATA=${DATA:-$HOME/darija-data/did.parquet}     # ma copie de did.parquet (chmod 600 : licence MADAR)
OUT=${OUT:-results/finetune_results.csv}
GPU=${GPU:-1}                                    # GPU 1 de srv-fisati (la M40 n'est pas à nous)
CKPT_BPE=${CKPT_BPE:-}                           # mini-GPT, notre tokenizer : chemin du model.pt
CKPT_GPT2=${CKPT_GPT2:-}                         # mini-GPT, tokenizer GPT-2 : chemin du model.pt

set -u
cd "$(dirname "$0")/.."
mkdir -p logs results
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU

if [ ! -f "$DATA" ]; then
    echo "Données introuvables : $DATA (règle DATA=... devant la commande)"; exit 1
fi

lancer() {   # lancer <nom du log> <arguments de finetune_classif.py...>
    local nom=$1; shift
    echo "=== $(date '+%d/%m %H:%M') début $nom"
    if python -u scripts/finetune_classif.py --data "$DATA" --out "$OUT" "$@" >> "logs/$nom.log" 2>&1; then
        echo "=== $(date '+%d/%m %H:%M') fin $nom"
    else
        echo "!!! $(date '+%d/%m %H:%M') ÉCHEC $nom : voir logs/$nom.log (on passe au suivant)"
    fi
}

phase_tfidf() {
    echo "=== $(date '+%d/%m %H:%M') début tfidf"
    python -u scripts/tfidf_fractions.py --data "$DATA" --out "$OUT" >> logs/tfidf.log 2>&1 \
        && echo "=== fin tfidf" || echo "!!! ÉCHEC tfidf : voir logs/tfidf.log"
}

phase_hf() {
    # modèles open source : learning rates habituels du fine-tuning de Transformers pré-entraînés
    lancer gpt2       --models openai-community/gpt2        --lrs 2e-5 5e-5
    lancer xlmr       --models FacebookAI/xlm-roberta-base  --lrs 2e-5 5e-5
    lancer darijabert --models SI2M-Lab/DarijaBERT          --lrs 2e-5 5e-5
}

phase_minigpt() {
    if [ -z "$CKPT_BPE" ] || [ -z "$CKPT_GPT2" ]; then
        echo "!!! CKPT_BPE et CKPT_GPT2 ne sont pas réglés : phase mini-GPT sautée"; return
    fi
    # grilles conseillées par Ammar : 1e-4 / 3e-4 avec pré-entraînement, 3e-4 / 1e-3 sans
    lancer minigpt_bpe     --models "minigpt:$CKPT_BPE"          --lrs 1e-4 3e-4
    lancer minigpt_gpt2tok --models "minigpt:$CKPT_GPT2"         --lrs 1e-4 3e-4
    lancer minigpt_scratch --models "minigpt-scratch:$CKPT_BPE"  --lrs 3e-4 1e-3
}

case "${1:-}" in
    tfidf)   phase_tfidf ;;
    hf)      phase_hf ;;
    minigpt) phase_minigpt ;;
    tout)    phase_tfidf; phase_hf; phase_minigpt ;;
    *) echo "Usage : bash scripts/run_finetune_all.sh [tfidf|hf|minigpt|tout]"; exit 1 ;;
esac
echo "=== $(date '+%d/%m %H:%M') terminé. Résultats : $OUT"
