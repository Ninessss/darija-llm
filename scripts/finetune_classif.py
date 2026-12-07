"""
Fine-tuning commun : identification du dialecte sur MADAR (4 classes : DZ, MA, TN, MSA).

Question (demandée par le prof) : un modèle pré-entraîné sur la darija avec notre tokenizer
atteint-il un niveau de performance donné avec MOINS D'ENTRAÎNEMENT que des modèles open source
pré-entraînés surtout sur de l'anglais / du français ?
Pour y répondre, chaque modèle est fine-tuné avec une fraction croissante du train
(1 % ... 100 %), plusieurs seeds et plusieurs learning rates, et on mesure le calcul (FLOPs).

Modèles acceptés dans --models :
    gpt2, FacebookAI/xlm-roberta-base, ...   un identifiant Hugging Face (ou un dossier local de modèle HF)
    minigpt:runs/B_bpe16k/model.pt           notre mini-GPT pré-entraîné (checkpoint de train_minigpt.py)
    minigpt-scratch:runs/B_bpe16k/model.pt   même architecture et même tokenizer, poids au hasard (sans pré-entraînement)

Exemples (depuis la racine du dépôt) :
    # test rapide
    python -u scripts/finetune_classif.py --data did.parquet --models gpt2 --fractions 0.05 --seeds 42 --epochs 1 --max_eval 80
    # run complet d'un modèle Hugging Face
    python -u scripts/finetune_classif.py --data did.parquet --models FacebookAI/xlm-roberta-base --lrs 2e-5 5e-5
    # notre mini-GPT (learning rates plus grands pour un petit modèle)
    python -u scripts/finetune_classif.py --data did.parquet --models minigpt:runs/B_bpe16k/model.pt --lrs 1e-4 3e-4

Sortie : une ligne par run (modèle x fraction x seed x learning rate) ajoutée à --out
(results/finetune_results.csv par défaut). Pour chaque (modèle, fraction, seed), on garde ensuite
le learning rate qui a la meilleure accuracy de VALIDATION ; le test n'est jamais utilisé pour choisir.
Aucune phrase de MADAR n'est affichée ni écrite (licence : recherche interne).

Reprise après une coupure : les runs déjà présents dans --out (même modèle, fraction, seed et lr)
sont sautés. On peut donc relancer exactement la même commande sans perdre ni dupliquer de lignes.

GPU sur srv-fisati : toujours lancer avec
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -u scripts/finetune_classif.py ...
(le script ne voit alors que le GPU 1 ; la M40 n'est pas à nous). Voir scripts/run_finetune_all.sh.

FLOPs : mesurés avec FlopCounterMode sur un batch réel, puis ramenés au token et multipliés par le
nombre de tokens traités. C'est une approximation : le coût de l'attention croît avec la longueur
des phrases, qui varie d'un batch à l'autre (à préciser dans le rapport).

Learning rates : --lrs s'applique à tous les modèles d'une même commande ; lancer le mini-GPT et
les modèles Hugging Face dans des commandes séparées (grilles différentes).
"""
import argparse, hashlib, math, os, subprocess, sys, time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode
try:
    from sklearn.metrics import accuracy_score, f1_score
except ImportError:   # machine sans scikit-learn (R9700) : mêmes calculs en numpy
    def accuracy_score(y, p):
        return float(np.mean(np.asarray(y) == np.asarray(p)))

    def f1_score(y, p, average="macro"):
        y, p = np.asarray(y), np.asarray(p)
        scores = []
        for c in np.unique(np.concatenate([y, p])):
            tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
            scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        return float(np.mean(scores))

CLASSES = ["DZ", "MA", "TN", "MSA"]
LAB2ID = {c: i for i, c in enumerate(CLASSES)}
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)


# ---------- 1. Réglages et données ----------

def lire_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="did.parquet")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--lrs", nargs="+", type=float, default=[2e-5, 5e-5])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3, help="arrêt anticipé : epochs sans progrès sur la validation")
    p.add_argument("--min_steps", type=int, default=100, help="nombre minimal de pas d'entraînement (petites fractions)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--max_eval", type=int, default=None, help="tests rapides : nombre de phrases gardées en val et test")
    p.add_argument("--out", default="results/finetune_results.csv")
    p.add_argument("--text_col", default="text")
    p.add_argument("--label_col", default="dialect")
    p.add_argument("--task", default="did_madar", choices=list(TASKS),
                   help="did_madar : dialecte DZ/MA/TN/MSA (did.parquet) ; "
                        "sentiment_arabizi : neg/pos en arabizi (sentiment.parquet, lettres latines)")
    return p.parse_args()


# Tâches disponibles : classes, et filtre des lignes (le reste du script est identique pour toutes)
TASKS = {
    "did_madar": dict(classes=["DZ", "MA", "TN", "MSA"], filtre=None),
    # sentiment en arabizi : uniquement les textes en lettres latines, classes neg / pos (neu retiré)
    "sentiment_arabizi": dict(classes=["neg", "pos"],
                              filtre=lambda df: df[(df["script"] == "latin") & df["label"].isin(["neg", "pos"])]),
}


def choisir_tache(task):
    """Fixe les classes de la tâche (utilisées partout dans le script)."""
    global CLASSES, LAB2ID
    CLASSES = TASKS[task]["classes"]
    LAB2ID = {c: i for i, c in enumerate(CLASSES)}


def charger_madar(path, text_col, label_col, task="did_madar"):
    df = pd.read_parquet(path)
    if TASKS[task]["filtre"] is not None:
        df = TASKS[task]["filtre"](df)
        print("Répartition par dialecte et source :",
              df.groupby(["dialect", "dataset"]).size().to_dict() if "dataset" in df else "")
    split = df["split"].replace({"dev": "val"})
    parts = {}
    for nom in ["train", "val", "test"]:
        d = df[split == nom]
        y = d[label_col].map(LAB2ID)
        if y.isna().any():
            raise ValueError(f"Étiquettes inconnues dans {nom} : {d[label_col][y.isna()].unique()}")
        parts[nom] = (d[text_col].astype(str).tolist(), y.astype(int).tolist(), d["id"].astype(str).tolist())
        print(f"{nom} : {len(d)} phrases, par classe {np.bincount(y, minlength=len(CLASSES)).tolist()}")
    # même test que tout le groupe : on doit voir « 792 12f738cb »
    ids = ",".join(sorted(parts["test"][2]))
    print("Empreinte du test :", len(parts["test"][2]), hashlib.md5(ids.encode()).hexdigest()[:8])
    return parts["train"], parts["val"], parts["test"]


def tirer_fraction(y, fraction, seed):
    """Indices d'une fraction du train, en gardant la proportion de chaque dialecte.
    Avec la même seed, la fraction 5 % est incluse dans la fraction 10 %, etc."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    idx = []
    for c in range(len(CLASSES)):
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        k = max(1, math.ceil(fraction * len(idx_c)))
        idx.extend(idx_c[:k])
    return np.sort(np.array(idx))


# ---------- 2. Modèles ----------

def est_minigpt(nom):
    return nom.startswith("minigpt:") or nom.startswith("minigpt-scratch:")


class MiniGPTPourClassif(torch.nn.Module):
    """Enveloppe le GPTClassifier d'Ammar pour qu'il s'utilise comme un modèle Hugging Face :
    model(input_ids=..., attention_mask=..., labels=...) -> objet avec .loss et .logits."""

    def __init__(self, clf):
        super().__init__()
        self.clf = clf

    def forward(self, input_ids, attention_mask, labels=None):
        logits = self.clf(input_ids, attention_mask.bool())
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SimpleNamespace(loss=loss, logits=logits)


def charger_tokenizer(nom):
    """Renvoie (tokenizer, id de remplissage, ajouter les tokens spéciaux ?, longueur max du modèle)."""
    if est_minigpt(nom):
        from src.minigpt import load_tokenizer
        ckpt = torch.load(nom.split(":", 1)[1], map_location="cpu", weights_only=True)
        tok, eos = load_tokenizer(ckpt["tokenizer"])
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        # comme scripts/finetune_did.py : pas de tokens spéciaux ; jamais plus long que block_size
        return tok, pad, False, int(ckpt["config"].get("block_size", 256))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(nom)
    if tok.pad_token is None:           # GPT-2 n'a pas de token de remplissage
        tok.pad_token = tok.eos_token
    lmax = tok.model_max_length if tok.model_max_length and tok.model_max_length < 100_000 else 512
    return tok, tok.pad_token_id, True, int(lmax)


def charger_modele(nom, pad_id):
    if est_minigpt(nom):
        from src.minigpt import GPT, GPTClassifier, GPTConfig, load_model
        chemin = nom.split(":", 1)[1]
        if nom.startswith("minigpt-scratch:"):
            ckpt = torch.load(chemin, map_location="cpu", weights_only=True)
            gpt = GPT(GPTConfig(**ckpt["config"]))      # même architecture, poids au hasard
        else:
            gpt, _, _ = load_model(chemin, device="cpu")
        gpt.train()
        return MiniGPTPourClassif(GPTClassifier(gpt, len(CLASSES)))
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(nom, num_labels=len(CLASSES))
    model.config.pad_token_id = pad_id
    return model


def tokeniser(tok, textes, max_len, speciaux):
    return tok(textes, truncation=True, max_length=max_len, add_special_tokens=speciaux)["input_ids"]


def faire_loader(tok, pad_id, speciaux, textes, y, batch_size, max_len, shuffle, seed=0):
    """Tokenise les phrases. Le remplissage se fait batch par batch, à la longueur
    de la plus longue phrase du batch : un tokenizer qui coupe en moins de tokens
    coûte vraiment moins de calcul."""
    enc = [ids or [pad_id] for ids in tokeniser(tok, textes, max_len, speciaux)]
    items = list(zip(enc, y))

    def assembler(batch):
        L = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            mask[i, :len(ids)] = 1
        return input_ids, mask, torch.tensor([lab for _, lab in batch])

    g = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=assembler, generator=g)


# ---------- 3. Mesure du calcul (FLOPs) ----------

def mesurer_flops(model, loader, device):
    """FLOPs par token, mesurés sur un batch : entraînement (forward + backward)
    et inférence (forward seul)."""
    ids, mask, y = next(iter(loader))
    ids, mask, y = ids.to(device), mask.to(device), y.to(device)
    model.train()
    with FlopCounterMode(display=False) as fc:
        model(input_ids=ids, attention_mask=mask, labels=y).loss.backward()
    f_train = fc.get_total_flops() / ids.numel()
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(input_ids=ids, attention_mask=mask)
    f_inf = fc.get_total_flops() / ids.numel()
    return f_train, f_inf


# ---------- 4. Entraînement et évaluation ----------

@torch.no_grad()
def evaluer(model, loader, device):
    model.eval()
    preds, vrais = [], []
    for ids, mask, y in loader:
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        preds += logits.argmax(1).cpu().tolist()
        vrais += y.tolist()
    return accuracy_score(vrais, preds), f1_score(vrais, preds, average="macro")


def entrainer(model, train_loader, val_loader, lr, epochs, patience, device, min_steps=100):
    """AdamW + early stopping sur l'accuracy de validation.
    Renvoie la meilleure accuracy de validation, l'epoch correspondante
    et le nombre de tokens traités (pour calculer les FLOPs)."""
    # petites fractions : assez d'epochs pour faire au moins min_steps pas d'entraînement
    epochs = max(epochs, math.ceil(min_steps / len(train_loader)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_acc, best_ep, best_state, sans_progres, n_tokens = -1, 0, None, 0, 0
    n_pas = 0
    for ep in range(1, epochs + 1):
        model.train()
        for ids, mask, y in train_loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            loss = model(input_ids=ids, attention_mask=mask, labels=y).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n_tokens += ids.numel()
            n_pas += 1
        acc, _ = evaluer(model, val_loader, device)
        print(f"    epoch {ep} : accuracy validation {acc:.3f}", flush=True)
        if acc > best_acc:
            best_acc, best_ep, sans_progres = acc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            sans_progres += 1
            if sans_progres >= patience and n_pas >= min_steps:   # jamais avant min_steps pas
                break
    model.load_state_dict(best_state)
    return best_acc, best_ep, n_tokens


# ---------- 5. Écriture des résultats ----------

def ecrire_ligne(ligne, chemin):
    """Ajoute une ligne au CSV tout de suite : rien n'est perdu si le script s'arrête."""
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    pd.DataFrame([ligne]).to_csv(chemin, mode="a", header=not os.path.exists(chemin), index=False)


def runs_deja_faits(chemin, task="did_madar"):
    """Clés (modèle, fraction, seed, lr) des runs complets de CETTE tâche déjà écrits dans le CSV."""
    if not os.path.exists(chemin):
        return set()
    df = pd.read_csv(chemin)
    if "task" in df.columns:            # un run de la tâche 1 ne doit pas faire sauter celui de la tâche 3
        df = df[df["task"].fillna("did_madar") == task]
    if "max_eval" in df.columns:        # les tests rapides ne comptent pas
        df = df[df["max_eval"].isna()]
    return {cle_run(m, f, s, lr) for m, f, s, lr in zip(df["model"], df["train_fraction"], df["seed"], df["lr"])}


def cle_run(modele, fraction, seed, lr):
    return (str(modele), round(float(fraction), 6), int(seed), float(f"{float(lr):.6g}"))


def commit_git():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "inconnu"


def donnees_pretrain(nom):
    if nom.startswith("minigpt-scratch:"):
        return "aucun"
    if nom.startswith("minigpt:"):
        return "darija"
    return "hf"


if __name__ == "__main__":
    for flux in (sys.stdout, sys.stderr):   # Windows (R9700) : éviter les erreurs d'encodage dans les logs
        try:
            flux.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = lire_args()
    choisir_tache(args.task)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", device)
    train, val, test = charger_madar(args.data, args.text_col, args.label_col, args.task)
    commit = commit_git()

    if args.max_eval:   # pour les tests rapides : on garde une partie de val et test
        iv = tirer_fraction(val[1], args.max_eval / len(val[1]), 0)
        it = tirer_fraction(test[1], args.max_eval / len(test[1]), 0)
        val = tuple([x[i] for i in iv] for x in val)
        test = tuple([x[i] for i in it] for x in test)
        print(f"Test rapide : {len(iv)} phrases de validation, {len(it)} de test")

    deja = set() if args.max_eval else runs_deja_faits(args.out, args.task)
    if deja:
        print(f"Reprise : {len(deja)} runs déjà présents dans {args.out} seront sautés")

    for nom in args.models:
        print(f"\n===== Modèle : {nom} =====", flush=True)
        tok, pad_id, speciaux, lmax = charger_tokenizer(nom)
        max_len = min(args.max_len, lmax)
        if max_len < args.max_len:
            print(f"max_len ramené à {max_len} (limite du modèle)")
        tokens_par_phrase = float(np.mean([len(x) for x in tokeniser(tok, test[0], max_len, speciaux)]))
        print(f"Tokens par phrase (test) : {tokens_par_phrase:.1f}")
        val_loader = faire_loader(tok, pad_id, speciaux, val[0], val[1], 64, max_len, False)
        test_loader = faire_loader(tok, pad_id, speciaux, test[0], test[1], 64, max_len, False)
        flops_train_tok = flops_inf_tok = None

        for f in args.fractions:
            for s in args.seeds:
                lrs = [lr for lr in args.lrs if cle_run(nom, f, s, lr) not in deja]
                if not lrs:
                    print(f"  fraction {f}, seed {s} : déjà fait, on passe", flush=True)
                    continue
                idx = tirer_fraction(train[1], f, s)
                train_loader = faire_loader(tok, pad_id, speciaux, [train[0][i] for i in idx],
                                            [train[1][i] for i in idx], args.batch_size, max_len, True, s)
                for lr in lrs:
                    print(f"  fraction {f}, seed {s}, lr {lr} ({len(idx)} phrases)", flush=True)
                    torch.manual_seed(s)
                    model = charger_modele(nom, pad_id).to(device)
                    if flops_train_tok is None:
                        flops_train_tok, flops_inf_tok = mesurer_flops(model, train_loader, device)
                    t0 = time.time()
                    val_acc, best_ep, n_tokens = entrainer(model, train_loader, val_loader, lr, args.epochs,
                                                           args.patience, device, args.min_steps)
                    acc, f1 = evaluer(model, test_loader, device)
                    print(f"  → test : accuracy {acc:.3f}, F1 macro {f1:.3f}", flush=True)
                    ecrire_ligne(dict(
                        model=nom, tokenizer=getattr(tok, "name_or_path", ""), pretrain_data=donnees_pretrain(nom),
                        task=args.task, train_fraction=f, n_train=len(idx), seed=s, lr=lr, epochs=best_ep,
                        val_accuracy=round(val_acc, 4), accuracy=round(acc, 4), f1_macro=round(f1, 4),
                        n_params=sum(p.numel() for p in model.parameters()),
                        tokens_par_phrase=round(tokens_par_phrase, 2),
                        train_flops=flops_train_tok * n_tokens,
                        flops_inference_par_phrase=flops_inf_tok * tokens_par_phrase,
                        train_time_s=round(time.time() - t0, 1), git_commit=commit, device=device,
                        max_eval=args.max_eval or "",
                    ), args.out)
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
