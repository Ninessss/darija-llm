"""Pré-entraînement COMPLET du mini-GPT sur le corpus multi-dialectes (modèles A et B du protocole commun).

    A : notre tokenizer  -> --tokenizer tokenizers/darija-bpe-16k-multi
    B : tokenizer GPT-2  -> --tokenizer gpt2   (même architecture, même nombre de pas : isole l'effet du tokenizer)

Pensé pour un run long (environ un jour) sur le GPU de l'école :
    - reprise automatique : relancer la MÊME commande reprend au dernier checkpoint (ckpt_last.pt) ;
    - checkpoints intermédiaires légers (ckpt_step*.pt) lisibles par load_model / finetune_classif.py ;
    - --max_hours : s'arrête proprement (checkpoint enregistré) avant une limite de temps, on relance ensuite ;
    - FLOPs de pré-entraînement mesurés (FlopCounterMode) et estimés (6 x paramètres x tokens) ;
    - bits par caractère sur la val / le test, globalement et PAR DIALECTE (diagnostic, pas le résultat principal) ;
    - --bench N : mesure seulement la vitesse sur N pas pour choisir --steps, puis s'arrête.

Exemples (depuis la racine du dépôt) :
    # 1) mesurer la vitesse pour choisir --steps
    python -u scripts/pretrain_minigpt.py --data ~/darija-data/pretrain_multi.parquet \\
        --tokenizer tokenizers/darija-bpe-16k-multi --n_layer 6 --n_head 6 --n_embd 384 --bench 30 --out runs/bench_A
    # 2) le vrai run (dans tmux)
    python -u scripts/pretrain_minigpt.py --data ~/darija-data/pretrain_multi.parquet \\
        --tokenizer tokenizers/darija-bpe-16k-multi --n_layer 6 --n_head 6 --n_embd 384 \\
        --steps 60000 --out runs/pretrain_A_bpe16k --gpu 0

Sorties dans --out : model.pt (final, format lu par load_model), ckpt_last.pt (reprise), ckpt_step*.pt,
log.csv, summary.json, samples.txt.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.minigpt import (GPT, GPTConfig, config_dict, encode_split, estimate_loss, evaluate_bpc,  # noqa: E402
                         generate, get_batch, load_tokenizer, lr_at, make_optimizer)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="corpus de build_pretrain_corpus.py (colonnes text, dialect, split)")
    p.add_argument("--tokenizer", required=True, help="tokenizers/darija-bpe-16k-multi (modèle A) ou gpt2 (modèle B)")
    p.add_argument("--cache_dir", default=os.path.expanduser("~/darija-cache"))
    p.add_argument("--max_eval_tokens", type=int, default=1_000_000)
    # modèle
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.1)
    # entraînement (recette validée par les ablations de l'Exp. 3 : AdamW, wd 0,1, warmup + cosinus, LayerNorm)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--grad_accum", type=int, default=1, help="moins de mémoire GPU, même résultat (utile pour gpt2)")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--ckpt_every", type=int, default=1000, help="fréquence de ckpt_last.pt (reprise)")
    p.add_argument("--keep_every", type=int, default=5000, help="fréquence des checkpoints intermédiaires gardés")
    p.add_argument("--max_hours", type=float, default=None, help="s'arrêter proprement après ce temps (on relance ensuite)")
    p.add_argument("--bench", type=int, default=0, help="mesurer la vitesse sur N pas puis s'arrêter")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--n_samples", type=int, default=5)
    return p.parse_args()


def file_signature(path):
    """Empreinte du fichier (taille + date) : le cache est refait si le corpus change, même au même chemin."""
    st = os.stat(path)
    return f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"


def tokenizer_signature(tok, name):
    vocab = tok.get_vocab()
    h = hashlib.md5(json.dumps(sorted(vocab.items())[:5000] + [len(vocab)], ensure_ascii=False).encode()).hexdigest()[:8]
    return f"{os.path.basename(os.path.normpath(name))}_{h}"


def measure_flops(model, train_tokens, micro, block, device, rng_seed=0):
    """FLOPs d'un micro-batch (forward + backward), mesurés par PyTorch."""
    from torch.utils.flop_counter import FlopCounterMode
    rng = np.random.default_rng(rng_seed)
    x, y = get_batch(train_tokens, micro, block, device, rng)
    with FlopCounterMode(display=False) as fc:
        _, loss = model(x, y)
        loss.backward()
    model.zero_grad(set_to_none=True)
    return fc.get_total_flops()


def save(path, payload):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)            # écriture atomique : un fichier jamais à moitié écrit, même en cas de coupure


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "summary.json")) and not a.bench:
        print(f"{a.out} déjà terminé (summary.json présent).")
        return
    device = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"
    print(f"Appareil : {device}" + (f" ({torch.cuda.get_device_name(a.gpu)})" if device != "cpu" else ""))
    t_launch = time.time()

    # ---------------------------------------------------------------- données (cache sûr)
    df = pd.read_parquet(a.data, columns=["text", "dialect", "split"])
    df = df[df["text"].astype(str).str.strip() != ""]
    tok, eos = load_tokenizer(a.tokenizer)
    key = hashlib.md5((file_signature(a.data) + tokenizer_signature(tok, a.tokenizer)).encode()).hexdigest()[:10]
    print(f"Tokenizer : {a.tokenizer} ({len(tok)} tokens) | clé de cache : {key}")
    data = {}
    for s in ["train", "val", "test"]:
        texts = df.loc[df["split"] == s, "text"].astype(str).tolist()
        data[s] = encode_split(tok, texts, os.path.join(a.cache_dir, f"pretrain_{key}_{s}.npz"), eos)
        print(f"{s:5s} : {len(texts):>9,} textes | {len(data[s][0]):>12,} tokens | {data[s][1]:>13,} caractères")
    train_tokens = data["train"][0]
    chars_per_token = data["train"][1] / max(len(train_tokens), 1)

    # ---------------------------------------------------------------- modèle et optimiseur
    torch.manual_seed(a.seed)
    cfg = GPTConfig(vocab_size=len(tok), block_size=a.block, n_layer=a.n_layer, n_head=a.n_head,
                    n_embd=a.n_embd, dropout=a.dropout, norm="layer")
    model = GPT(cfg).to(device)
    n_all, n_core = model.n_params(False), model.n_params(True)
    print(f"Paramètres : {n_all / 1e6:.2f} M au total, {n_core / 1e6:.2f} M hors embeddings")
    opt = make_optimizer(model, "adamw", a.lr, a.wd)
    assert a.batch % a.grad_accum == 0, "--batch doit être divisible par --grad_accum"
    micro = a.batch // a.grad_accum
    flops_step = measure_flops(model, train_tokens, micro, a.block, device) * a.grad_accum
    tokens_step = a.batch * a.block
    print(f"FLOPs mesurés par pas : {flops_step:.3e} | tokens par pas : {tokens_step:,} "
          f"| total prévu ({a.steps} pas) : {flops_step * a.steps:.3e}")

    # ---------------------------------------------------------------- reprise
    rng = np.random.default_rng(a.seed)
    start, log, elapsed_before = 0, [], 0.0
    last = os.path.join(a.out, "ckpt_last.pt")
    if os.path.exists(last) and not a.bench:
        ck = torch.load(last, map_location=device, weights_only=True)
        if ck["config"] != config_dict(cfg) or ck["tokenizer"] != a.tokenizer:
            raise SystemExit("ckpt_last.pt ne correspond pas à cette configuration : change --out ou supprime-le.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = json.loads(ck["numpy_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        start, log, elapsed_before = ck["step"], json.loads(ck["log"]), ck.get("elapsed_s", 0.0)
        print(f"Reprise au pas {start} (checkpoint {last})")

    def payload(step, full):
        p = {"model": model.state_dict(), "config": config_dict(cfg), "tokenizer": a.tokenizer, "step": step,
             "flops_pretrain": flops_step * step, "tokens_vus": tokens_step * step}
        if full:
            p.update({"optimizer": opt.state_dict(), "numpy_rng": json.dumps(rng.bit_generator.state),
                      "torch_rng": torch.get_rng_state(), "log": json.dumps(log),
                      "elapsed_s": elapsed_before + time.time() - t0})
        return p

    # ---------------------------------------------------------------- entraînement
    steps = a.bench if a.bench else a.steps
    t0, run_loss, n_run, stopped = time.time(), 0.0, 0, False
    model.train()
    for step in range(start, steps + 1):
        if not a.bench and (step % a.eval_every == 0 or step == steps) and (step > start or start == 0):
            val_loss = estimate_loss(model, data["val"][0], micro, a.block, device, n_batches=10 * a.grad_accum)
            log.append({"step": step, "tokens_vus": step * tokens_step, "flops": step * flops_step,
                        "lr": lr_at(step, a.steps, a.lr, "warmup_cosine"),
                        "train_loss": run_loss / n_run if n_run else float("nan"), "val_loss": val_loss,
                        "temps_s": round(elapsed_before + time.time() - t0, 1)})
            pd.DataFrame(log).to_csv(os.path.join(a.out, "log.csv"), index=False)
            print(f"pas {step:>7} | lr {log[-1]['lr']:.2e} | train {log[-1]['train_loss']:.3f} | val {val_loss:.3f} "
                  f"| {(elapsed_before + time.time() - t0) / 60:.0f} min", flush=True)
            run_loss, n_run = 0.0, 0
            if not np.isfinite(val_loss):
                raise SystemExit("La loss a divergé : baisse --lr.")
        if step == steps:
            break
        if not a.bench and step > start and step % a.ckpt_every == 0:
            save(last, payload(step, True))
        if not a.bench and step > 0 and step % a.keep_every == 0:
            save(os.path.join(a.out, f"ckpt_step{step}.pt"), payload(step, False))
        if a.max_hours and (time.time() - t_launch) / 3600 > a.max_hours:
            save(last, payload(step, True))
            print(f"Limite de {a.max_hours} h atteinte au pas {step} : checkpoint enregistré. "
                  "Relance la même commande pour continuer.")
            stopped = True
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, "warmup_cosine")
        opt.zero_grad(set_to_none=True)
        for _ in range(a.grad_accum):
            x, y = get_batch(train_tokens, micro, a.block, device, rng)
            _, loss = model(x, y)
            (loss / a.grad_accum).backward()
            run_loss += loss.item() / a.grad_accum
        if a.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        n_run += 1
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    if a.bench:
        sec = elapsed / max(a.bench, 1)
        print(f"\nVitesse : {sec:.3f} s par pas | {tokens_step / sec:,.0f} tokens/s")
        for h in [6, 12, 24]:
            print(f"  en {h:>2} h : environ {int(h * 3600 / sec):,} pas "
                  f"(= {int(h * 3600 / sec) * tokens_step / len(train_tokens):.1f} passages sur le corpus)")
        print("Mémoire GPU max :", f"{torch.cuda.max_memory_allocated(a.gpu) / 2**30:.1f} Go" if device != "cpu" else "-")
        return
    if stopped:
        return

    # ---------------------------------------------------------------- évaluation finale (diagnostic)
    model.eval()
    res = {}
    for s in ["val", "test"]:
        res[s] = evaluate_bpc(model, data[s][0], data[s][1], a.block, device, batch_size=micro,
                              max_tokens=a.max_eval_tokens)
        print(f"{s:5s} : {res[s]['bpc']:.4f} bits par caractère")
    par_dialecte = {}
    for d, g in df[df["split"] == "test"].groupby("dialect"):
        toks = encode_split(tok, g["text"].astype(str).tolist(),
                            os.path.join(a.cache_dir, f"pretrain_{key}_test_{d}.npz"), eos)
        if len(toks[0]) > a.block + 1:
            par_dialecte[d] = round(evaluate_bpc(model, toks[0], toks[1], a.block, device, batch_size=micro,
                                                 max_tokens=a.max_eval_tokens)["bpc"], 4)
    print("Bits par caractère par dialecte (test) :", par_dialecte)

    samples = [generate(model, tok, "", device=device, eos_id=eos) for _ in range(a.n_samples)]
    with open(os.path.join(a.out, "samples.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(f"--- {i + 1}\n{s}" for i, s in enumerate(samples)))

    total_flops = flops_step * a.steps
    summary = {
        "args": vars(a), "model": config_dict(cfg), "params_total": n_all, "params_hors_embeddings": n_core,
        "train_tokens_disponibles": int(len(train_tokens)), "caracteres_par_token": round(chars_per_token, 3),
        "tokens_vus": int(a.steps * tokens_step),
        "passages_sur_le_corpus": round(a.steps * tokens_step / max(len(train_tokens), 1), 2),
        "flops_pretrain_mesures": total_flops, "flops_pretrain_6N": 6 * n_all * a.steps * tokens_step,
        "val": res["val"], "test": res["test"], "bpc_test_par_dialecte": par_dialecte,
        "temps_total_h": round(log[-1]["temps_s"] / 3600, 2) if log else None, "device": device,
    }
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    save(os.path.join(a.out, "model.pt"), payload(a.steps, False))
    print(f"Terminé. Modèle final : {os.path.join(a.out, 'model.pt')} | FLOPs de pré-entraînement : {total_flops:.3e}")


if __name__ == "__main__":
    main()
