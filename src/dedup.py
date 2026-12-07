"""Empreintes de textes pour détecter les doublons et les fuites entre jeux de données.

Deux textes qui ne diffèrent que par la casse, la ponctuation, les emojis, les
diacritiques, le tatweel, les variantes d'alef ou les espaces ont la même empreinte.
"""

import re
import unicodedata

import numpy as np
import pandas as pd

_DIACRITIQUES = re.compile(r"[ً-ْٰـ]")
_ALEF = re.compile(r"[أإآٱ]")
_NON_MOT = re.compile(r"[^\w\s]")
_ESPACES = re.compile(r"\s+")


def cle(texte) -> str:
    """Forme normalisée d'un texte, utilisée pour la comparaison."""
    if not isinstance(texte, str):
        return ""
    t = unicodedata.normalize("NFKC", texte).lower()
    t = _DIACRITIQUES.sub("", t)
    t = _ALEF.sub("ا", t)
    t = _NON_MOT.sub(" ", t)
    return _ESPACES.sub(" ", t).strip()


def empreintes(textes: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie (empreintes uint64, masque des textes non vides)."""
    cles = textes.map(cle)
    h = pd.util.hash_pandas_object(cles, index=False).to_numpy()
    return h, (cles != "").to_numpy()
