"""Démo interactive de la soutenance : notre mini-GPT A sur les trois tâches.

Onglets :
  1. Dialecte (tâche 1)      : probabilités DZ / MA / TN / MSA ;
  2. Sentiment (tâche 3)     : positif ou négatif, pour un commentaire en arabizi ;
  3. Arabizi → arabe (tâche 4) : sortie du modèle à côté de celle des règles écrites à la main.

Tourne sur le processeur d'un PC (le modèle fait 17 M de paramètres) : pas besoin de GPU ni du serveur.
L'interface reste en local (http://127.0.0.1:7860) : jamais de lien public (share=False).

Lancement, depuis la racine du dépôt :
    python demo/app_soutenance.py --models_dir runs/demo
où runs/demo contient classif_did.pt, classif_sentiment.pt et translit_model.pt
(rapatriés du serveur ; ils ne vont jamais sur Git).
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "scripts"))

from src.minigpt import GPT, GPTClassifier, GPTConfig, load_tokenizer  # noqa: E402

NOMS_CLASSES = {
    "DZ": "Algérien (DZ)", "MA": "Marocain (MA)", "TN": "Tunisien (TN)", "MSA": "Arabe standard (MSA)",
    "neg": "Négatif", "pos": "Positif",
}
EXEMPLES_DIALECTE = [   # phrases inventées pour la démo (aucune ne vient de MADAR)
    "شنو كدير دابا؟ بغيت نمشي للسوق",
    "واش راك تدير؟ راني عيان بزاف",
    "شنوة تعمل توا؟ نحب نمشي للسوق",
    "ماذا تفعل الآن؟ أريد الذهاب إلى السوق",
]
EXEMPLES_SENTIMENT = [  # phrases inventées
    "had l film zwin bzaf, 3jebni",
    "service khayeb barcha, ma3jebnich",
    "bravo 3lik, khedma mezyana",
    "ma7ebitch hadchi, khsara flous",
]
EXEMPLES_TRANSLIT = ["wach nta labas", "3afak ji m3aya", "kanbghik bzaf", "chokran bzaf 3la lmosa3ada"]


class Classifieur:
    """Recharge un classifieur enregistré par scripts/train_demo_classif.py."""

    def __init__(self, chemin):
        ck = torch.load(chemin, map_location="cpu", weights_only=True)
        self.classes = ck["classes"]
        self.max_len = ck["max_len"]
        self.infos = ck
        self.tok, _ = load_tokenizer(ck["tokenizer"])
        self.modele = GPTClassifier(GPT(GPTConfig(**ck["gpt_config"])), len(self.classes))
        self.modele.load_state_dict(ck["classifier"])
        self.modele.eval()

    @torch.no_grad()
    def predire(self, texte):
        texte = (texte or "").strip()
        if not texte:
            return {}
        ids = self.tok(texte, truncation=True, max_length=self.max_len, add_special_tokens=False)["input_ids"]
        ids = ids or [0]
        x = torch.tensor([ids])
        probas = F.softmax(self.modele(x, torch.ones_like(x, dtype=torch.bool)), dim=-1)[0]
        return {NOMS_CLASSES.get(c, c): float(p) for c, p in zip(self.classes, probas)}


def charger(models_dir):
    """Charge ce qui est disponible ; un modèle absent désactive seulement son onglet."""
    modeles, messages = {}, []
    for cle, fichier in [("did", "classif_did.pt"), ("sentiment", "classif_sentiment.pt")]:
        chemin = os.path.join(models_dir, fichier)
        if os.path.exists(chemin):
            modeles[cle] = Classifieur(chemin)
            i = modeles[cle].infos
            messages.append(f"{fichier} : accuracy de test {i['test_accuracy']:.1%} "
                            f"({i['n_train']} phrases d'entraînement)")
        else:
            messages.append(f"{fichier} introuvable dans {models_dir} : onglet désactivé")
    chemin = os.path.join(models_dir, "translit_model.pt")
    if os.path.exists(chemin):
        from translit_arabizi import Wrapped, normalize, rules_translit
        modeles["translit"] = (Wrapped(f"minigpt:{chemin}", "cpu"), normalize, rules_translit)
        messages.append("translit_model.pt : chargé")
    else:
        messages.append(f"translit_model.pt introuvable dans {models_dir} : onglet désactivé")
    return modeles, messages


def construire(modeles, messages):
    import gradio as gr

    def dialecte(texte):
        return modeles["did"].predire(texte) if "did" in modeles else {"Modèle absent": 1.0}

    def sentiment(texte):
        return modeles["sentiment"].predire(texte) if "sentiment" in modeles else {"Modèle absent": 1.0}

    def translit(texte):
        if "translit" not in modeles or not (texte or "").strip():
            return "", ""
        w, normalize, regles = modeles["translit"]
        src = normalize(texte)
        return w.translit(src), regles(src)

    with gr.Blocks(title="Les LLM parlent-ils maghrébin ? — Démo") as app:
        gr.Markdown("# Les LLM parlent-ils maghrébin ?\nNotre mini-GPT A (17 M de paramètres, "
                    "tokenizer darija), fine-tuné sur chaque tâche. Tout tourne en local sur ce PC.")
        with gr.Tab("1. Dialecte"):
            gr.Markdown("Écrivez une phrase en **lettres arabes** : le modèle dit de quel dialecte elle vient.")
            e1 = gr.Textbox(label="Phrase", rtl=True, lines=2)
            s1 = gr.Label(label="Probabilités", num_top_classes=4)
            gr.Button("Identifier le dialecte", variant="primary").click(dialecte, e1, s1)
            e1.submit(dialecte, e1, s1)
            gr.Examples(EXEMPLES_DIALECTE, e1)
        with gr.Tab("2. Sentiment (arabizi)"):
            gr.Markdown("Écrivez un commentaire en **arabizi** (lettres latines et chiffres 3, 7, 9…).")
            e2 = gr.Textbox(label="Commentaire", lines=2)
            s2 = gr.Label(label="Sentiment", num_top_classes=2)
            gr.Button("Analyser le sentiment", variant="primary").click(sentiment, e2, s2)
            e2.submit(sentiment, e2, s2)
            gr.Examples(EXEMPLES_SENTIMENT, e2)
        with gr.Tab("3. Arabizi → arabe"):
            gr.Markdown("Écrivez une phrase en **arabizi** : le modèle la réécrit en lettres arabes. "
                        "À droite, les règles écrites à la main (3 → ع, 7 → ح…), pour comparer.")
            e3 = gr.Textbox(label="Arabizi", lines=1)
            with gr.Row():
                s3a = gr.Textbox(label="Modèle A", rtl=True)
                s3b = gr.Textbox(label="Règles écrites à la main", rtl=True)
            gr.Button("Convertir", variant="primary").click(translit, e3, [s3a, s3b])
            e3.submit(translit, e3, [s3a, s3b])
            gr.Examples(EXEMPLES_TRANSLIT, e3)
        gr.Markdown("**Modèles chargés :**\n" + "\n".join(f"- {m}" for m in messages))
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models_dir", default=os.path.join(RACINE, "runs", "demo"))
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    modeles, messages = charger(a.models_dir)
    for m in messages:
        print(m)
    construire(modeles, messages).launch(server_name="127.0.0.1", server_port=a.port, share=False,
                                         inbrowser=True)


if __name__ == "__main__":
    main()
