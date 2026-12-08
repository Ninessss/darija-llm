"""Tâche 4 : convertir la darija écrite en arabizi (lettres latines + chiffres) vers l'écriture arabe.

    « 3afak ji m3aya »  ->  « عافاك جي معايا »

Données : DODa, Darija Open Dataset (github.com/darija-open-dataset/dataset, fichier sentences/sentences.csv,
colonnes darija / eng / darija_ar). Licence CC BY-NC 4.0 : usage non commercial, en citant la source.
DODa n'est PAS dans notre corpus de pré-entraînement ; on vérifie en plus qu'aucune phrase de val/test
n'y figure (DarijaBridge, dans lm.parquet, pourrait en contenir).

Le modèle (mini-GPT A/B ou GPT-2 de Hugging Face) apprend à écrire la suite de « arabizi = » :
    entrée : « 3afak ji m3aya = »      sortie attendue : « عافاك جي معايا<fin> »
La loss ne porte que sur la partie arabe. Mesures sur le test : CER (taux d'erreur par caractère, ↓),
WER (par mot, ↓) et part de phrases exactes (↑). Référence minimale : conversion par règles (3->ع, 7->ح…).

Étape 1 — préparer les données (CPU, là où se trouve le corpus de pré-entraînement) :
    python scripts/translit_arabizi.py prepare --doda dataset/sentences/sentences.csv \\
        --pretrain ~/darija-data/pretrain_multi.parquet --out ~/darija-data/translit_doda.parquet
Étape 2 — référence par règles (CPU, quelques secondes) :
    python scripts/translit_arabizi.py rules --data ~/darija-data/translit_doda.parquet
Étape 3 — fine-tuning + évaluation (GPU : Colab T4 suffit) :
    python -u scripts/translit_arabizi.py train --data translit_doda.parquet \\
        --models minigpt:runs/pretrain_A_bpe16k/model.pt minigpt-scratch:runs/pretrain_A_bpe16k/model.pt hf:gpt2 \\
        --fractions 0.1 1.0 --seeds 42 43 44
Résultats : results/translit_results.csv (une ligne par run, chiffres uniquement) ;
prédictions détaillées dans runs/translit/ (hors Git).
"""

import argparse
import hashlib
import math
import os
import re
import subprocess
import sys
import time
import unicodedata

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

# ----------------------------------------------------------------------------- normalisation
# Mêmes règles que le nettoyage commun (notebooks/00b_nettoyage.ipynb) : le texte ressemble à celui du pré-entraînement.
RULES = [
    (r"<[^>]+>|&[a-z]+;", " "),
    (r"https?://\S+|www\.\S+", " "),
    ("[ً-ٰٟۖ-ۭـ]", ""),   # diacritiques (dont la chadda) + tatweel
    ("[آأإٱ]", "ا"),             # variantes de l'alef -> ا
    (r"([^\W\d_])\1{2,}", r"\1\1"),                     # lettres répétées 3 fois ou plus -> 2
]


def normalize(t):
    t = unicodedata.normalize("NFKC", str(t)).lower()   # minuscules : l'arabizi réel n'utilise pas les majuscules de DODa
    for pat, rep in RULES:
        t = re.sub(pat, rep, t)
    return re.sub(r"\s+", " ", t).strip()


# ----------------------------------------------------------------------------- distances
def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def scores(refs, hyps):
    ce = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    we = sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps))
    return {"cer": ce / max(1, sum(len(r) for r in refs)),
            "wer": we / max(1, sum(len(r.split()) for r in refs)),
            "exact": float(np.mean([r == h for r, h in zip(refs, hyps)]))}


# ----------------------------------------------------------------------------- 1) préparation
def prepare(a):
    d = pd.read_csv(a.doda)
    d = d.rename(columns={"darija": "src", "darija_ar": "tgt"})[["src", "tgt"]].dropna()
    d["src"], d["tgt"] = d["src"].map(normalize), d["tgt"].map(normalize)
    d = d[(d.src != "") & (d.tgt != "") & (d.src.str.len() <= a.max_chars) & (d.tgt.str.len() <= a.max_chars)]
    d = d[d.src.str.contains(r"[a-z]") & d.tgt.str.contains(r"[؀-ۿ]")]   # vrai arabizi -> vraie écriture arabe
    d = d.drop_duplicates(["src", "tgt"]).reset_index(drop=True)
    # même phrase arabe (variantes d'orthographe arabizi) -> toujours dans le même split : pas de fuite
    g = d.tgt.map(lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16) % 1000 / 1000)
    d["split"] = np.where(g < a.test_frac, "test", np.where(g < 2 * a.test_frac, "val", "train"))
    if a.pretrain and os.path.exists(a.pretrain):
        seen = set(pd.read_parquet(a.pretrain, columns=["text"])["text"].map(normalize))
        leak = d.split.ne("train") & d.tgt.isin(seen)
        print(f"Phrases de val/test déjà vues au pré-entraînement : {int(leak.sum())} -> retirées")
        d = d[~leak]
    else:
        print("ATTENTION : pas de vérification de fuite (--pretrain absent).")
    d.insert(0, "id", [hashlib.sha1(f"{s}\t{t}".encode()).hexdigest()[:12] for s, t in zip(d.src, d.tgt)])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    d.to_parquet(a.out, index=False)
    print(f"{len(d):,} paires -> {a.out}")
    print(d.groupby("split").agg(paires=("id", "size"), car_arabizi=("src", lambda s: round(s.str.len().mean(), 1))))


# ----------------------------------------------------------------------------- 2) référence par règles
DIGRAPHS = [("ch", "ش"), ("sh", "ش"), ("gh", "غ"), ("kh", "خ"), ("ou", "و"), ("th", "ث"), ("dj", "ج")]
SINGLE = {"a": "ا", "b": "ب", "t": "ت", "j": "ج", "7": "ح", "5": "خ", "d": "د", "r": "ر", "z": "ز", "s": "س",
          "3": "ع", "4": "غ", "f": "ف", "9": "ق", "8": "ه", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه",
          "w": "و", "o": "و", "u": "و", "y": "ي", "i": "ي", "e": "", "2": "ء", "g": "ك", "p": "ب", "v": "ف",
          "q": "ق", "c": "ك", "x": "كس", "?": "؟"}


def rules_translit(text):
    out = []
    for word in text.split():
        w = re.sub(r"([a-z])\1", r"\1", word)        # lettre doublée (chadda) -> simple
        res, i = "", 0
        while i < len(w):
            two = w[i:i + 2]
            hit = next((ar for lat, ar in DIGRAPHS if two == lat), None)
            if hit:
                res, i = res + hit, i + 2
                continue
            c = w[i]
            res += ("ا" if i == 0 and c in "ei" else SINGLE.get(c, c))
            i += 1
        out.append(res)
    return " ".join(out)


def rules(a):
    d = pd.read_parquet(a.data)
    for s in ["val", "test"]:
        part = d[d.split == s]
        r = scores(part.tgt.tolist(), [rules_translit(x) for x in part.src])
        print(f"règles | {s:4s} | CER {r['cer']:.3f} | WER {r['wer']:.3f} | exactes {r['exact']:.3f}")
        if s == "test":
            write_row(a.out, dict(task="translit_arabizi", model="regles", tokenizer="-", pretrain_data="-",
                                  train_fraction=0, n_train=0, seed=-1, lr=0, epochs=0,
                                  cer=round(r["cer"], 4), wer=round(r["wer"], 4), exact=round(r["exact"], 4),
                                  n_params=0, train_flops=0, train_time_s=0, n_test=len(part), git_commit=git_commit()))


# ----------------------------------------------------------------------------- 3) modèles
class Wrapped:
    """Interface commune : mini-GPT (nos checkpoints) ou modèle causal Hugging Face (gpt2)."""

    def __init__(self, spec, device):
        kind, _, path = spec.partition(":")
        self.kind, self.device = kind, device
        if kind in ("minigpt", "minigpt-scratch"):
            from src.minigpt import GPT, GPTConfig, load_model, load_tokenizer
            if kind == "minigpt":
                self.model, self.tok, self.eos = load_model(path, device="cpu")
                self.pretrain = "darija"
            else:
                ck = torch.load(path, map_location="cpu", weights_only=True)
                self.model = GPT(GPTConfig(**ck["config"]))
                self.tok, self.eos = load_tokenizer(ck["tokenizer"])
                self.pretrain = "aucun"
            self.block = self.model.cfg.block_size
            self.tokenizer_name = os.path.basename(os.path.normpath(
                torch.load(path, map_location="cpu", weights_only=True)["tokenizer"]))
        elif kind == "hf":
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForCausalLM.from_pretrained(path)
            self.eos = self.tok.eos_token_id
            self.block = min(getattr(self.model.config, "n_positions", 1024), 1024)
            self.pretrain, self.tokenizer_name = "open-source", path
        else:
            raise ValueError(f"modèle inconnu : {spec} (minigpt:, minigpt-scratch:, hf:)")
        self.model.to(device)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def logits(self, x):
        if self.kind == "hf":
            return self.model(input_ids=x).logits
        return self.model(x)[0]

    def encode_pair(self, src, tgt, max_len):
        p = self.tok(src + " =", add_special_tokens=False)["input_ids"]
        t = self.tok(" " + tgt, add_special_tokens=False)["input_ids"] + [self.eos]
        seq = (p + t)[:min(max_len, self.block) + 1]
        lab = ([-100] * len(p) + t)[:len(seq)]
        return seq, lab

    @torch.no_grad()
    def translit(self, src, max_new=None):
        self.model.eval()
        ids = self.tok(src + " =", add_special_tokens=False)["input_ids"]
        max_new = max_new or (2 * len(ids) + 8)
        out = []
        for _ in range(max_new):
            x = torch.tensor([(ids + out)[-self.block:]], device=self.device)
            nxt = int(self.logits(x)[0, -1].argmax())
            if nxt == self.eos:
                break
            out.append(nxt)
            if "\n" in self.tok.decode(out[-1:]):
                break
            if len(out) % 8 == 0 and len(self.tok.decode(out)) > 1.5 * len(src) + 10:
                break                                   # sortie déjà bien plus longue que l'entrée : on coupe
        self.model.train()
        return normalize(self.tok.decode(out, skip_special_tokens=True))


def lr_cosine(step, total, base, warmup=0.05, floor=0.1):
    w = max(1, int(warmup * total))
    if step < w:
        return base * (step + 1) / w
    t = (step - w) / max(1, total - w)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def batches(pairs, batch, rng, pad):
    idx = rng.permutation(len(pairs))
    for i in range(0, len(idx), batch):
        chunk = [pairs[j] for j in idx[i:i + batch]]
        T = max(len(s) for s, _ in chunk)
        X = torch.full((len(chunk), T - 1), pad, dtype=torch.long)
        Y = torch.full((len(chunk), T - 1), -100, dtype=torch.long)
        for k, (s, l) in enumerate(chunk):
            X[k, :len(s) - 1] = torch.tensor(s[:-1])
            Y[k, :len(s) - 1] = torch.tensor(l[1:])
        yield X, Y


def evaluate(w, part, limit=None):
    part = part.iloc[:limit] if limit else part
    hyps = [w.translit(s) for s in part.src]
    return scores(part.tgt.tolist(), hyps), hyps


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "?"


def write_row(path, row):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def done_runs(path):
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path)
    return {(m, round(float(f), 6), int(s), float(f"{lr:.6g}")) for m, f, s, lr in
            zip(d.model, d.train_fraction, d.seed, d.lr)}


def train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = pd.read_parquet(a.data)
    tr_all, va, te = d[d.split == "train"], d[d.split == "val"], d[d.split == "test"]
    te = te.sample(n=min(a.max_test, len(te)), random_state=0) if a.max_test else te
    print(f"Appareil : {device} | train {len(tr_all):,} | val {len(va):,} (évalué sur {a.val_eval}) | test {len(te):,}")
    deja = done_runs(a.out)
    for spec in a.models:
        for frac in a.fractions:
            for seed in a.seeds:
                for lr in a.lrs:
                    key = (spec, round(frac, 6), seed, float(f"{lr:.6g}"))
                    if key in deja:
                        print(f"déjà fait : {key}")
                        continue
                    torch.manual_seed(seed)
                    rng = np.random.default_rng(seed)
                    w = Wrapped(spec, device)
                    tr = tr_all.sample(frac=frac, random_state=seed) if frac < 1 else tr_all
                    pairs = [w.encode_pair(s, t, a.max_len) for s, t in zip(tr.src, tr.tgt)]
                    n_tok = sum(len(s) for s, _ in pairs)
                    opt = torch.optim.AdamW(w.model.parameters(), lr=lr, weight_decay=0.01)
                    steps_ep = math.ceil(len(pairs) / a.batch)
                    epochs = max(a.epochs, math.ceil(a.min_steps / steps_ep))   # petites fractions : assez de pas
                    total, n_pas = epochs * steps_ep, 0
                    best, best_state, best_ep, bad, t0 = 9.9, None, 0, 0, time.time()
                    print(f"\n=== {spec} | fraction {frac} ({len(pairs):,} paires) | seed {seed} | lr {lr}")
                    for ep in range(1, epochs + 1):
                        w.model.train()
                        losses = []
                        for X, Y in batches(pairs, a.batch, rng, w.pad):
                            X, Y = X.to(device), Y.to(device)
                            lg = w.logits(X)
                            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), Y.reshape(-1), ignore_index=-100)
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(w.model.parameters(), 1.0)
                            for g in opt.param_groups:       # warmup 5 % puis décroissance cosinus jusqu'à 10 %
                                g["lr"] = lr_cosine(n_pas, total, lr)
                            opt.step()
                            n_pas += 1
                            losses.append(loss.item())
                        r, _ = evaluate(w, va, a.val_eval)
                        print(f"  epoch {ep:>2} | loss {np.mean(losses):.3f} | val CER {r['cer']:.3f} | {time.time() - t0:.0f} s",
                              flush=True)
                        if r["cer"] < best - 1e-4:
                            best, best_ep, bad = r["cer"], ep, 0
                            best_state = {k: v.detach().cpu().clone() for k, v in w.model.state_dict().items()}
                        else:
                            bad += 1
                            if bad >= a.patience and n_pas >= a.min_steps:
                                break
                    w.model.load_state_dict(best_state)
                    if a.save_dir and w.kind != "hf":   # modèle de démo : même format que les checkpoints du mini-GPT
                        os.makedirs(a.save_dir, exist_ok=True)
                        ck = torch.load(spec.partition(":")[2], map_location="cpu", weights_only=True)
                        torch.save({"model": best_state, "config": ck["config"], "tokenizer": ck["tokenizer"],
                                    "tache": "translit_arabizi", "source": spec, "train_fraction": frac, "seed": seed},
                                   os.path.join(a.save_dir, "translit_model.pt"))
                        print(f"  modèle de démo enregistré dans {a.save_dir}/translit_model.pt")
                    r, hyps = evaluate(w, te)
                    secs = time.time() - t0
                    print(f"  -> test : CER {r['cer']:.3f} | WER {r['wer']:.3f} | exactes {r['exact']:.3f} (epoch {best_ep})")
                    write_row(a.out, dict(task="translit_arabizi", model=spec, tokenizer=w.tokenizer_name,
                                          pretrain_data=w.pretrain, train_fraction=frac, n_train=len(pairs), seed=seed,
                                          lr=lr, epochs=best_ep, cer=round(r["cer"], 4), wer=round(r["wer"], 4),
                                          exact=round(r["exact"], 4), n_params=w.n_params,
                                          train_flops=float(6 * w.n_params * n_tok * best_ep),
                                          train_time_s=round(secs, 1), n_test=len(te), git_commit=git_commit()))
                    os.makedirs(a.pred_dir, exist_ok=True)
                    tag = re.sub(r"[^\w.-]+", "_", f"{spec}_f{frac}_s{seed}_lr{lr}")
                    pd.DataFrame({"id": te.id, "prediction": hyps}).to_csv(
                        os.path.join(a.pred_dir, f"{tag}.csv"), index=False)
                    del w, opt
                    if device == "cuda":
                        torch.cuda.empty_cache()


def demo(a):
    """Démo en direct : arabizi -> écriture arabe, avec le modèle enregistré et, pour comparer, les règles."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = Wrapped(f"minigpt:{a.ckpt}", device)
    phrases = a.text or iter(lambda: input("arabizi (Entrée vide pour quitter) > "), "")
    for t in phrases:
        src = normalize(t)
        print(f"{t}\n  modèle : {w.translit(src)}\n  règles : {rules_translit(src)}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--doda", required=True, help="sentences/sentences.csv du dépôt DODa")
    pp.add_argument("--pretrain", default=None, help="corpus de pré-entraînement, pour la vérification de fuite")
    pp.add_argument("--out", required=True)
    pp.add_argument("--max_chars", type=int, default=150)
    pp.add_argument("--test_frac", type=float, default=0.1)
    pr = sub.add_parser("rules")
    pr.add_argument("--data", required=True)
    pr.add_argument("--out", default=os.path.join(ROOT, "results", "translit_results.csv"))
    pt = sub.add_parser("train")
    pt.add_argument("--data", required=True)
    pt.add_argument("--models", nargs="+", required=True, help="minigpt:CKPT, minigpt-scratch:CKPT, hf:gpt2")
    pt.add_argument("--fractions", nargs="+", type=float, default=[1.0])
    pt.add_argument("--seeds", nargs="+", type=int, default=[42])
    pt.add_argument("--lrs", nargs="+", type=float, default=[3e-4])
    pt.add_argument("--epochs", type=int, default=15)
    pt.add_argument("--patience", type=int, default=3)
    pt.add_argument("--min_steps", type=int, default=300, help="jamais d'arrêt anticipé avant ce nombre de pas")
    pt.add_argument("--batch", type=int, default=32)
    pt.add_argument("--max_len", type=int, default=128)
    pt.add_argument("--val_eval", type=int, default=300, help="phrases de val décodées à chaque epoch")
    pt.add_argument("--max_test", type=int, default=2000, help="phrases de test décodées (0 = toutes)")
    pt.add_argument("--out", default=os.path.join(ROOT, "results", "translit_results.csv"))
    pt.add_argument("--pred_dir", default=os.path.join(ROOT, "runs", "translit"))
    pt.add_argument("--save_dir", default=None, help="enregistre le modèle fine-tuné (pour la démo)")
    pd_ = sub.add_parser("demo", help="convertir des phrases avec un modèle enregistré par --save_dir")
    pd_.add_argument("--ckpt", required=True)
    pd_.add_argument("--text", nargs="*", default=None, help="phrases en arabizi (sinon : mode interactif)")
    a = p.parse_args()
    {"prepare": prepare, "rules": rules, "train": train, "demo": demo}[a.cmd](a)


if __name__ == "__main__":
    main()
