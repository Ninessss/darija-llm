# Validation du protocole LLM — MADAR

Généré le 2026-12-07 10:18:24 UTC. Lecture seule : aucune donnée source ni aucun résultat existant n'est modifié.

## Données
- Fichier : `/Users/nouss/Downloads/darija-llm/data/processed/did.parquet`
- **OK** — dimensions 7956 × 15 conformes
- **OK** — les 15 colonnes correspondent au schéma MADAR documenté
- **Incohérence documentaire** — `CONTEXTE_PROJET.md` cite une colonne `target`, absente du parquet réel ; le parquet et `data/README.md` ont ici un schéma de 15 colonnes.
- **OK** — tous les IDs du dataset sont renseignés et uniques
- **OK** — répartition des splits {'train': 6364, 'val': 800, 'test': 792}
- **OK** — quatre classes équilibrées : {'DZ': 1989, 'MA': 1989, 'MSA': 1989, 'TN': 1989}
- **OK** — label est identique à dialect sur les lignes MADAR
- **OK** — chaque split respecte les effectifs par classe : {'test': {'DZ': 198, 'MA': 198, 'MSA': 198, 'TN': 198}, 'train': {'DZ': 1591, 'MA': 1591, 'MSA': 1591, 'TN': 1591}, 'val': {'DZ': 200, 'MA': 200, 'MSA': 200, 'TN': 200}}

## IDs de test et few-shot
- **OK** — `test_ids.json` contient 792 IDs uniques
- **OK** — les IDs de test du parquet égalent exactement ceux de test_ids.json
- **OK** — hash des IDs de test = `12f738cb` (MD5 de IDs triés, joints par virgules, 8 premiers caractères)
- **OK** — few_shot_ids.json contient 20 IDs uniques (effectif : 20)
- **OK** — les 20 IDs few-shot existent tous et appartiennent exclusivement au train
- **OK** — aucun ID few-shot n'est dans le test
- **OK** — échantillon équilibré, 5 par classe : {'DZ': 5, 'MA': 5, 'MSA': 5, 'TN': 5}

## Résumé tokenisation
- **OK** — colonnes du CSV présentes : ['hf_id', 'max_tokens', 'mean_tokens_per_phrase', 'median_tokens_per_phrase', 'min_tokens', 'model', 'n_phrases', 'vocab_size']
- **OK** — le CSV contient exactement les quatre modèles attendus
- **OK** — chaque modèle couvre 792 phrases et ses statistiques sont cohérentes (max ≤ 128)
- **Limite** — Le CSV est agrégé et ne contient pas d'IDs par phrase ; il ne permet pas de prouver que chaque tokenizer a traité les mêmes 792 textes, seulement que les effectifs et modèles concordent.
- FLOPs : aucun fichier de mesure présent ; aucune mesure FLOPs n'est revendiquée.

## Bilan

**0 erreur(s) détectée(s).**
Tous les contrôles bloquants définis ci-dessus sont réussis.
