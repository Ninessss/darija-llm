"""Démo interactive de la soutenance : notre mini-GPT A sur les trois tâches.

Onglets :
  1. Dialecte (tâche 1)      : probabilités DZ / MA / TN / MSA ;
  2. Sentiment (tâche 3)     : positif ou négatif, pour un commentaire en arabizi ;
  3. Arabizi → arabe (tâche 4) : sortie du modèle à côté de celle des règles écrites à la main ;
  4. Tokenisation            : notre tokenizer darija face à celui de GPT-2 (nombre de tokens, coût).

Tourne sur le processeur (le modèle fait 17 M de paramètres) : pas besoin de GPU.
L'interface écoute seulement sur 127.0.0.1:7860 et s'ouvre via un tunnel SSH : jamais de lien public
(share=False).

Lancement, depuis la racine du dépôt :
    python demo/app_soutenance.py --models_dir runs/demo
où runs/demo contient classif_did.pt, classif_sentiment.pt et translit_model.pt
(rapatriés du serveur ; ils ne vont jamais sur Git).
"""
import argparse
import os
import sys
import time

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
    "3jebni l film",          # paire avec négation : à montrer ensemble
    "ma3jebnich l film",
]
EXEMPLES_TOKENS = [     # phrases inventées
    "واش راك تدير؟ راني عيان بزاف",
    "شنو كدير دابا؟ بغيت نمشي للسوق",
    "had l film zwin bzaf, 3jebni",
]
N_PARAMS = {"A": 16.9e6, "GPT-2": 124e6}

# Style : tons chauds et sobres (fond ivoire, accent terre cuite, titres à empattements).
ACCENT, ACCENT_FONCE = "#C96442", "#B05535"
CSS = """
.gradio-container { max-width: 920px !important; margin: 0 auto !important; }
#entete { text-align: center; padding: 28px 0 8px; }
#entete h1 { font-family: 'Source Serif 4', Georgia, serif; font-weight: 500; font-size: 2.3rem;
             letter-spacing: -0.01em; color: #1F1E1D; margin-bottom: 6px; }
#entete p { color: #6B6A63; font-size: 0.98rem; max-width: 640px; margin: 0 auto; }
.pastille { display: inline-block; background: #F0E6DD; color: #8A4A32; border-radius: 999px;
            padding: 3px 12px; font-size: 0.8rem; margin-bottom: 12px; }
.tab-nav, [role="tablist"] { justify-content: center; border-bottom: none !important; gap: 6px; }
[role="tab"] { border-radius: 999px !important; padding: 6px 16px !important; color: #6B6A63 !important;
               border: 1px solid transparent !important; }
[role="tab"][aria-selected="true"] { background: #FFFFFF !important; color: #1F1E1D !important;
               border: 1px solid #E8E6DC !important; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
[role="tab"][aria-selected="true"]::after { display: none !important; }
.consigne { color: #6B6A63; text-align: center; margin: 6px 0 2px; }
.infos { color: #8C8A80; font-size: 0.85rem; text-align: center; }
.infos p { margin: 0; }
.limite { background: #FBF3E8; border: 1px solid #F0DFC6; border-radius: 12px; padding: 10px 14px;
          color: #7A5A2E; font-size: 0.9rem; }
textarea, input { font-size: 1.05rem !important; }
#pied { color: #8C8A80; font-size: 0.82rem; text-align: center; padding: 18px 0 8px; }
footer { display: none !important; }
meter.bar { background: #F3E3DA !important; border-radius: 999px; }
meter.bar::-webkit-meter-optimum-value, meter.bar::-webkit-meter-suboptimum-value { background: #C96442 !important; border-radius: 999px; }
meter.bar::-moz-meter-bar { background: #C96442 !important; }
meter.bar::-webkit-meter-bar { background: #F3E3DA !important; border: none; }
[data-testid="label-output-value"] { font-family: 'Source Serif 4', Georgia, serif; font-weight: 500; }
"""
HEAD = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        'family=Source+Serif+4:wght@400;500&display=swap">')
JS_CLAIR = "() => { document.body.classList.remove('dark'); }"   # toujours en thème clair


def theme():
    import gradio as gr
    t = gr.themes.Base(
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_lg,
    )
    return t.set(
        body_background_fill="#F5F4EF", body_text_color="#1F1E1D", body_text_color_subdued="#6B6A63",
        background_fill_secondary="#FAF9F5", border_color_primary="#E8E6DC",
        block_background_fill="#FFFFFF", block_border_color="#E8E6DC", block_radius="16px",
        block_shadow="0 1px 3px rgba(31,30,29,.05)", block_label_text_color="#6B6A63",
        block_label_background_fill="#FFFFFF", block_label_border_color="#E8E6DC",
        block_title_text_color="#6B6A63",
        input_background_fill="#FAF9F5", input_border_color="#E8E6DC", input_border_color_focus=ACCENT,
        input_radius="12px",
        button_primary_background_fill=ACCENT, button_primary_background_fill_hover=ACCENT_FONCE,
        button_primary_text_color="#FFFFFF", button_primary_border_color=ACCENT, button_large_radius="12px",
        button_secondary_background_fill="#FFFFFF", button_secondary_border_color="#E8E6DC",
        color_accent=ACCENT, color_accent_soft="#F3E3DA", link_text_color=ACCENT,
    )   # pour le coût d'inférence ≈ 2 × paramètres × tokens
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
        t0 = time.perf_counter()
        probas = F.softmax(self.modele(x, torch.ones_like(x, dtype=torch.bool)), dim=-1)[0]
        self.dernier = (len(ids), (time.perf_counter() - t0) * 1000)
        return {NOMS_CLASSES.get(c, c): float(p) for c, p in zip(self.classes, probas)}

    def resume(self):
        """Une ligne sous le résultat : ce que le modèle a vu et ce que ça a coûté."""
        i = self.infos
        n_tok, ms = getattr(self, "dernier", (0, 0.0))
        return (f"Modèle A · 17 M de paramètres · entraîné sur {i['n_train']} phrases · "
                f"accuracy de test {i['test_accuracy']:.1%} · {n_tok} tokens · réponse en {ms:.0f} ms (CPU)")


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
        if "did" not in modeles:
            return {"Modèle absent": 1.0}, ""
        return modeles["did"].predire(texte), modeles["did"].resume()

    def sentiment(texte):
        if "sentiment" not in modeles:
            return {"Modèle absent": 1.0}, ""
        return modeles["sentiment"].predire(texte), modeles["sentiment"].resume()

    toks = {}
    if "did" in modeles:
        toks["A"] = modeles["did"].tok
        try:
            toks["GPT-2"], _ = load_tokenizer("gpt2")
        except Exception as e:   # pas de réseau ni de cache : l'onglet montre seulement A
            print(f"Tokenizer GPT-2 indisponible : {e}")

    def morceaux(tok, texte):
        ids = tok(texte, add_special_tokens=False)["input_ids"]
        out = []
        for k, i in enumerate(ids):
            m = tok.decode([i]).replace("\ufffd", "▯")   # ▯ = morceau d'une lettre (octet isolé)
            out.append((m if m.strip() else "␣", "a" if k % 2 == 0 else "b"))
        return out, len(ids)

    def tokenisation(texte):
        texte = (texte or "").strip()
        if not texte or not toks:
            return [], [], ""
        resultats = {nom: morceaux(t, texte) for nom, t in toks.items()}
        lignes = []
        for nom, (_, n) in resultats.items():
            lignes.append(f"- **{nom}** : {n} tokens · coût d'une prédiction ≈ 2 × paramètres × tokens "
                          f"= {2 * N_PARAMS[nom] * n:.1e} FLOPs")
        if len(resultats) == 2:
            na, ng = resultats["A"][1], resultats["GPT-2"][1]
            cout = (N_PARAMS["GPT-2"] * ng) / max(1, N_PARAMS["A"] * na)
            if ng > na:
                debut = f"GPT-2 découpe cette phrase en **{ng / na:.1f}× plus de tokens** ({ng} contre {na}) et"
            elif ng < na:
                debut = (f"GPT-2 découpe cette phrase en **moins de tokens** ({ng} contre {na}), "
                         f"mais son modèle est 7× plus gros : il")
            else:
                debut = f"Même nombre de tokens ({na}), mais GPT-2 est 7× plus gros : il"
            lignes.append(f"\n{debut} coûte **{cout:.0f}× plus de calcul** que notre modèle A.")
        vide = []
        return (resultats.get("A", (vide, 0))[0], resultats.get("GPT-2", (vide, 0))[0], "\n".join(lignes))

    def translit(texte):
        if "translit" not in modeles or not (texte or "").strip():
            return "", ""
        w, normalize, regles = modeles["translit"]
        src = normalize(texte)
        return w.translit(src), regles(src)

    with gr.Blocks(title="Les LLM parlent-ils maghrébin ? — Démo") as app:
        gr.HTML('<div id="entete"><span class="pastille">Démo · IMT Nord Europe</span>'
                '<h1>Les LLM parlent-ils maghrébin ?</h1>'
                '<p>Notre mini-GPT A : 17 M de paramètres et un tokenizer darija, fine-tuné sur chaque tâche. '
                'Il tourne sur le processeur du serveur de l\'école, sans GPU.</p></div>')
        with gr.Tab("1. Dialecte"):
            gr.Markdown("Écrivez une phrase en **lettres arabes** : le modèle dit de quel dialecte elle vient.", elem_classes="consigne")
            e1 = gr.Textbox(label="Phrase", rtl=True, lines=2)
            s1 = gr.Label(label="Probabilités", num_top_classes=4)
            i1 = gr.Markdown(elem_classes="infos")
            gr.Button("Identifier le dialecte", variant="primary").click(dialecte, e1, [s1, i1])
            e1.submit(dialecte, e1, [s1, i1])
            gr.Examples(EXEMPLES_DIALECTE, e1)
        with gr.Tab("2. Sentiment (arabizi)"):
            gr.Markdown("Écrivez un commentaire en **arabizi** (lettres latines et chiffres 3, 7, 9…).", elem_classes="consigne")
            e2 = gr.Textbox(label="Commentaire", lines=2)
            s2 = gr.Label(label="Sentiment", num_top_classes=2)
            i2 = gr.Markdown(elem_classes="infos")
            gr.Button("Analyser le sentiment", variant="primary").click(sentiment, e2, [s2, i2])
            e2.submit(sentiment, e2, [s2, i2])
            gr.Examples(EXEMPLES_SENTIMENT, e2)
            gr.Markdown("*Limite connue : la négation darija « ma…ch » (ma3jebnich = je n'ai pas aimé) "
                        "est parfois mal comprise par ce petit modèle.*", elem_classes="limite")
        with gr.Tab("3. Arabizi → arabe"):
            gr.Markdown("Écrivez une phrase en **arabizi** : le modèle la réécrit en lettres arabes. "
                        "À droite, les règles écrites à la main (3 → ع, 7 → ح…), pour comparer.",
                        elem_classes="consigne")
            e3 = gr.Textbox(label="Arabizi", lines=1)
            with gr.Row():
                s3a = gr.Textbox(label="Modèle A", rtl=True)
                s3b = gr.Textbox(label="Règles écrites à la main", rtl=True)
            gr.Button("Convertir", variant="primary").click(translit, e3, [s3a, s3b])
            e3.submit(translit, e3, [s3a, s3b])
            gr.Examples(EXEMPLES_TRANSLIT, e3)
        with gr.Tab("4. Tokenisation"):
            gr.Markdown("Comment chaque tokenizer découpe la phrase. Moins de tokens = moins de calcul. "
                        "▯ = morceau de lettre : GPT-2 coupe certaines lettres arabes en octets.",
                        elem_classes="consigne")
            e4 = gr.Textbox(label="Phrase", lines=1)
            with gr.Row():
                s4a = gr.HighlightedText(label="Notre tokenizer darija (BPE 16k)", show_legend=False,
                                         combine_adjacent=False, show_inline_category=False, color_map={"a": "#EFCBB8", "b": "#D3DEEA"})
                s4b = gr.HighlightedText(label="Tokenizer de GPT-2", show_legend=False,
                                         combine_adjacent=False, show_inline_category=False, color_map={"a": "#EFCBB8", "b": "#D3DEEA"})
            i4 = gr.Markdown()
            gr.Button("Comparer", variant="primary").click(tokenisation, e4, [s4a, s4b, i4])
            e4.submit(tokenisation, e4, [s4a, s4b, i4])
            gr.Examples(EXEMPLES_TOKENS, e4)
        gr.HTML('<div id="pied">' + " · ".join(messages) + "<br>Phrases d'exemple inventées · "
                "accès local via tunnel SSH, aucun lien public</div>")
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
                                         inbrowser=False, theme=theme(), css=CSS, js=JS_CLAIR, head=HEAD)


if __name__ == "__main__":
    main()
