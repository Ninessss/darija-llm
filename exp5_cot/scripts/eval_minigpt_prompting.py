import argparse
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

PROMPT_FILES = {
    "zs": "madar-dialect-zs-v1.txt",
    "fs": "madar-dialect-fs-v1.txt",
    "cot": "madar-dialect-cot-v1.txt",
}
VALID_LABELS = {"DZ", "MA", "TN", "MSA"}


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        n_embd = cfg["n_embd"]
        self.n_head = cfg["n_head"]
        self.head_dim = n_embd // self.n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = cfg.get("dropout", 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        n_embd = cfg["n_embd"]
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(cfg.get("dropout", 0.1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        n_embd = cfg["n_embd"]
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.block_size = cfg["block_size"]
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])
        self.pos_emb = nn.Embedding(cfg["block_size"], cfg["n_embd"])
        self.drop = nn.Dropout(cfg.get("dropout", 0.1))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layer"])])
        self.ln_f = nn.LayerNorm(cfg["n_embd"])
        self.head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)


def load_minigpt(checkpoint_path: str, device: str):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    model = MiniGPT(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    tok_path = Path(ckpt["tokenizer"])
    if not tok_path.exists():
        raise FileNotFoundError(
            f"Tokenizer introuvable : {tok_path}. Copie-le depuis ton PC vers ~/exp_cot/{tok_path}"
        )

    json_file = tok_path / "tokenizer.json" if tok_path.is_dir() else tok_path
    if json_file.exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(json_file))
        encode_fn = lambda s: tok.encode(s).ids
        decode_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(tok_path))
        encode_fn = lambda s: tok.encode(s, add_special_tokens=False)
        decode_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)

    return model, encode_fn, decode_fn, cfg["block_size"]


@torch.no_grad()
def generate_greedy(model, prompt_ids: list[int], max_new_tokens: int, block_size: int, device: str) -> list[int]:
    if not prompt_ids:
        prompt_ids = [0]
    idx = torch.tensor([prompt_ids[-block_size:]], dtype=torch.long, device=device)
    generated = []

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx = torch.cat((idx, next_token), dim=1)
        generated.append(int(next_token.item()))

    return generated


def parse_args():
    parser = argparse.ArgumentParser(description="Évaluation MADAR (ZS / FS / CoT) sur model.pt (Mini-GPT).")
    parser.add_argument("--checkpoint", type=str, default="model.pt")
    parser.add_argument("--condition", type=str, required=True, choices=["zs", "fs", "cot"])
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--parquet", type=str, default="data/did.parquet")
    parser.add_argument("--prompts-dir", type=str, default="prompts")
    parser.add_argument("--output-root", type=str, default="runs/madar-dialect-cot-v1")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split-col", type=str, default="split")
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    return parser.parse_args()


def build_few_shot_block(few_shot_path: Path) -> str:
    data = json.loads(few_shot_path.read_text(encoding="utf-8"))
    return "\n\n".join(f"Phrase : {ex['text']}\nDIALECT: {ex['dialect']}" for ex in data["examples"])


def parse_dialect(raw_output: str) -> str:
    matches = re.findall(r"DIALECT:\s*(DZ|MA|TN|MSA)\b", raw_output.strip(), flags=re.IGNORECASE)
    if not matches:
        return "INVALID"
    label = matches[-1].upper()
    return label if label in VALID_LABELS else "INVALID"


def load_done_ids(jsonl_path: Path) -> set[int]:
    if not jsonl_path.exists():
        return set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        return {int(json.loads(line)["id"]) for line in f if line.strip()}


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, encode_fn, decode_fn, block_size = load_minigpt(args.checkpoint, device)

    prompts_dir = Path(args.prompts_dir)
    prompt_file = prompts_dir / PROMPT_FILES[args.condition]
    prompt_template = prompt_file.read_text(encoding="utf-8")
    few_shot_block = build_few_shot_block(prompts_dir / "few_shot_examples.json") if args.condition == "fs" else ""

    df = pd.read_parquet(args.parquet)
    sub_df = df[df[args.split_col].astype(str).str.lower() == args.split.lower()].copy()
    if args.limit is not None:
        sub_df = sub_df.head(args.limit)

    run_dir = Path(args.output_root) / args.split / "minigpt" / args.condition
    run_dir.mkdir(parents=True, exist_ok=True)
    preds_path = run_dir / "predictions.jsonl"
    meta_path = run_dir / "run_meta.json"

    meta = {
        "model_key": "minigpt",
        "checkpoint": args.checkpoint,
        "condition": args.condition,
        "split": args.split,
        "num_samples": len(sub_df),
        "prompt_file": str(prompt_file),
        "block_size": block_size,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "seed": args.seed,
        "device": device,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    done_ids = load_done_ids(preds_path)

    with preds_path.open("a", encoding="utf-8") as out_f:
        for idx, row in tqdm(sub_df.iterrows(), total=len(sub_df), desc=f"minigpt-{args.condition}"):
            sample_id = int(idx)
            if sample_id in done_ids:
                continue

            text = str(row[args.text_col]).strip()
            gold = str(row[args.label_col]).strip()
            prompt_text = prompt_template.format(text=text, few_shot_block=few_shot_block)

            t0 = time.perf_counter()
            prompt_ids = encode_fn(prompt_text)
            gen_ids = generate_greedy(model, prompt_ids, args.max_new_tokens, block_size, device)
            raw_output = decode_fn(gen_ids).strip()
            latency = round(time.perf_counter() - t0, 3)

            pred = parse_dialect(raw_output)
            record = {
                "id": sample_id,
                "gold": gold,
                "pred": pred,
                "is_valid": pred != "INVALID",
                "raw_output": raw_output,
                "latency_s": latency,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

    print(f"Terminé. Résultats enregistrés dans {preds_path}")


if __name__ == "__main__":
    main()
