import argparse
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_FILES = {
    "zs": "madar-dialect-zs-v1.txt",
    "fs": "madar-dialect-fs-v1.txt",
    "cot": "madar-dialect-cot-v1.txt",
}

VALID_LABELS = {"DZ", "MA", "TN", "MSA"}


def parse_args():
    parser = argparse.ArgumentParser(description="Évaluation MADAR (ZS / FS / CoT) sur modèles Instruct.")
    parser.add_argument("--model", type=str, required=True, help="Clé du modèle dans configs/models.json (ex: qwen, llama, gemma, atlas)")
    parser.add_argument("--condition", type=str, required=True, choices=["zs", "fs", "cot"], help="Condition d'évaluation")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Split à évaluer")
    parser.add_argument("--parquet", type=str, default="data/did.parquet", help="Chemin vers did.parquet")
    parser.add_argument("--models-config", type=str, default="configs/models.json", help="Fichier JSON des modèles figés")
    parser.add_argument("--prompts-dir", type=str, default="prompts", help="Dossier contenant les prompts et few_shot_examples.json")
    parser.add_argument("--output-root", type=str, default="runs/madar-dialect-cot-v1", help="Dossier racine des sorties")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Limite identique de tokens générés")
    parser.add_argument("--seed", type=int, default=42, help="Seed documentée")
    parser.add_argument("--limit", type=int, default=None, help="Nombre max de phrases (utile pour le pilote sur val)")
    parser.add_argument("--split-col", type=str, default="split")
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_few_shot_block(few_shot_path: Path) -> str:
    data = json.loads(few_shot_path.read_text(encoding="utf-8"))
    blocks = []
    for ex in data["examples"]:
        blocks.append(f"Phrase : {ex['text']}\nDIALECT: {ex['dialect']}")
    return "\n\n".join(blocks)


def parse_dialect(raw_output: str) -> str:
    # Cherche la dernière occurrence valide de "DIALECT: <CODE>"
    matches = re.findall(r"DIALECT:\s*(DZ|MA|TN|MSA)\b", raw_output.strip(), flags=re.IGNORECASE)
    if not matches:
        return "INVALID"
    label = matches[-1].upper()
    return label if label in VALID_LABELS else "INVALID"


def load_done_ids(jsonl_path: Path) -> set[int]:
    if not jsonl_path.exists():
        return set()
    done = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(int(json.loads(line)["id"]))
    return done


def main():
    args = parse_args()
    set_seed(args.seed)

    # 1. Charger la configuration du modèle
    models_cfg = json.loads(Path(args.models_config).read_text(encoding="utf-8"))
    if args.model not in models_cfg:
        raise ValueError(f"Modèle '{args.model}' absent de {args.models_config}. Disponibles : {list(models_cfg.keys())}")
    repo_id = models_cfg[args.model]["repo_id"]
    revision = models_cfg[args.model].get("revision")

    # 2. Charger le prompt et les exemples few-shot si nécessaire
    prompts_dir = Path(args.prompts_dir)
    prompt_file = prompts_dir / PROMPT_FILES[args.condition]
    prompt_template = prompt_file.read_text(encoding="utf-8")
    few_shot_block = build_few_shot_block(prompts_dir / "few_shot_examples.json") if args.condition == "fs" else ""

    # 3. Charger les données MADAR
    df = pd.read_parquet(args.parquet)
    sub_df = df[df[args.split_col].astype(str).str.lower() == args.split.lower()].copy()
    if sub_df.empty:
        raise ValueError(f"Aucune donnée pour le split '{args.split}'.")

    if args.limit is not None:
        sub_df = sub_df.head(args.limit)

    # 4. Préparer le dossier de sortie (sépare val et test)
    run_dir = Path(args.output_root) / args.split / args.model / args.condition
    run_dir.mkdir(parents=True, exist_ok=True)
    preds_path = run_dir / "predictions.jsonl"
    meta_path = run_dir / "run_meta.json"

    # 5. Charger le tokenizer et le modèle
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Chargement de {repo_id} (revision={revision}) en {dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()

    # 6. Sauvegarder les métadonnées du run
    meta = {
        "model_key": args.model,
        "repo_id": repo_id,
        "revision": revision,
        "condition": args.condition,
        "split": args.split,
        "num_samples": len(sub_df),
        "prompt_file": str(prompt_file),
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "seed": args.seed,
        "dtype": str(dtype),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. Boucle d'inférence avec reprise automatique
    done_ids = load_done_ids(preds_path)
    if done_ids:
        print(f"Reprise détectée : {len(done_ids)}/{len(sub_df)} phrases déjà traitées.")

    with preds_path.open("a", encoding="utf-8") as out_f:
        for idx, row in tqdm(sub_df.iterrows(), total=len(sub_df), desc=f"{args.model}-{args.condition}"):
            sample_id = int(idx)
            if sample_id in done_ids:
                continue

            text = str(row[args.text_col]).strip()
            gold = str(row[args.label_col]).strip()

            prompt_text = prompt_template.format(text=text, few_shot_block=few_shot_block)
            messages = [{"role": "user", "content": prompt_text}]
            formatted_input = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = tokenizer(formatted_input, return_tensors="pt").to(model.device)
            input_len = inputs["input_ids"].shape[1]

            t0 = time.perf_counter()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                )
            latency = round(time.perf_counter() - t0, 3)

            gen_tokens = outputs[0][input_len:]
            raw_output = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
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