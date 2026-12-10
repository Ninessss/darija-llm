"""Entraîne une fois notre mini-GPT A sur une tâche de classification et ENREGISTRE le modèle,
pour la démo interactive de la soutenance (demo/app_soutenance.py).

Réutilise exactement les fonctions de scripts/finetune_classif.py (mêmes données, même découpage,
même entraînement AdamW + arrêt anticipé sur la validation) : seule la sauvegarde est en plus.

Exemples (depuis la racine du dépôt, sur le serveur) :
    # tâche 1 : dialecte sur MADAR (meilleur lr de A : 5e-5)
    python -u scripts/train_demo_classif.py --task did_madar --data ~/darija-data/did.parquet \
        --ckpt runs/pretrain_A_bpe16k/model.pt --lr 5e-5 --out runs/demo/classif_did.pt
    # tâche 3 : sentiment en arabizi (meilleur lr de A : 1e-4)
    python -u scripts/train_demo_classif.py --task sentiment_arabizi --data ~/darija-data/sentiment.parquet \
        --label_col label --ckpt runs/pretrain_A_bpe16k/model.pt --lr 1e-4 --fraction 0.1 \
        --out runs/demo/classif_sentiment.pt

Le fichier .pt contient les poids du classifieur (entraîné sur MADAR : licence de recherche interne).
Il ne doit JAMAIS aller sur Git : il reste dans runs/ (ignoré) et sur le PC de la démo.
Aucune phrase n'est affichée ni écrite.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
import finetune_classif as fc   # noqa: E402  (script d'Ines : mêmes fonctions que les résultats du deck)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=list(fc.TASKS))
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True, help="checkpoint du mini-GPT pré-entraîné (model.pt)")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--fraction", type=float, default=1.0, help="part du train utilisée (1.0 = tout)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--min_steps", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--text_col", default="text")
    p.add_argument("--label_col", default="dialect")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    fc.choisir_tache(a.task)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", device, flush=True)
    train, val, test = fc.charger_madar(a.data, a.text_col, a.label_col, a.task)

    nom = f"minigpt:{a.ckpt}"
    tok, pad_id, speciaux, lmax = fc.charger_tokenizer(nom)
    max_len = min(a.max_len, lmax)
    idx = fc.tirer_fraction(train[1], a.fraction, a.seed)
    train_loader = fc.faire_loader(tok, pad_id, speciaux, [train[0][i] for i in idx],
                                   [train[1][i] for i in idx], a.batch_size, max_len, True, a.seed)
    val_loader = fc.faire_loader(tok, pad_id, speciaux, val[0], val[1], 64, max_len, False)
    test_loader = fc.faire_loader(tok, pad_id, speciaux, test[0], test[1], 64, max_len, False)

    torch.manual_seed(a.seed)
    model = fc.charger_modele(nom, pad_id).to(device)
    print(f"Entraînement sur {len(idx)} phrases, lr {a.lr}", flush=True)
    t0 = time.time()
    val_acc, best_ep, _ = fc.entrainer(model, train_loader, val_loader, a.lr, a.epochs, a.patience,
                                       device, a.min_steps)
    acc, f1 = fc.evaluer(model, test_loader, device)
    print(f"→ test : accuracy {acc:.3f}, F1 macro {f1:.3f} (epoch {best_ep}, {time.time() - t0:.0f} s)",
          flush=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({
        "classifier": {k: v.detach().cpu() for k, v in model.clf.state_dict().items()},
        "gpt_config": ck["config"],
        "tokenizer": ck["tokenizer"],
        "classes": list(fc.CLASSES),
        "task": a.task,
        "max_len": int(max_len),
        "lr": a.lr,
        "n_train": int(len(idx)),
        "val_accuracy": round(float(val_acc), 4),
        "test_accuracy": round(float(acc), 4),
        "test_f1_macro": round(float(f1), 4),
    }, a.out)
    print(f"Modèle enregistré : {a.out} ({os.path.getsize(a.out) / 1e6:.0f} Mo)", flush=True)


if __name__ == "__main__":
    main()
