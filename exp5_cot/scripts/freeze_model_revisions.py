import json
from pathlib import Path
from huggingface_hub import HfApi

# Remplace l'identifiant d'Atlas si le dépôt exact est différent
MODELS = {
    "qwen": "Qwen/Qwen2.5-3B-Instruct",
    "llama": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma": "google/gemma-2-2b-it",
    "atlas": "MBZUAI-Paris/Atlas-Chat-2B",
}

def main():
    api = HfApi()
    output = {}

    for key, repo_id in MODELS.items():
        try:
            info = api.model_info(repo_id)
            output[key] = {
                "repo_id": repo_id,
                "revision": info.sha,
            }
            print(f"[OK] {key}: {repo_id} -> {info.sha}")
        except Exception as e:
            output[key] = {
                "repo_id": repo_id,
                "revision": None,
                "error": str(e),
            }
            print(f"[ERREUR] {key} ({repo_id}): {e}")

    out_path = Path("configs/models.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nFichier généré : {out_path}")

if __name__ == "__main__":
    main()