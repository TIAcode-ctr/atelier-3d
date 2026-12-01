"""
Traduction français → anglais.

Point-E ne comprend que l'anglais (encodeur CLIP). La traduction se fait donc
en coulisses : le texte anglais n'est jamais renvoyé à l'interface.
"""
import re
import threading
from functools import lru_cache

from django.conf import settings

_verrou = threading.Lock()
_etat = {}


def _charger():
    with _verrou:
        if "modele" not in _etat:
            from transformers import MarianMTModel, MarianTokenizer

            nom = settings.TEXTE3D["TRADUCTEUR"]
            _etat["tok"] = MarianTokenizer.from_pretrained(nom)
            # Petit modèle : le processeur suffit et la mémoire GPU reste à Point-E.
            _etat["modele"] = MarianMTModel.from_pretrained(nom).eval()
    return _etat["tok"], _etat["modele"]


@lru_cache(maxsize=256)
def fr_vers_en(texte):
    """Traduit une description française en anglais (résultat mis en cache)."""
    import torch

    texte = re.sub(r"\s+", " ", texte).strip()
    if not texte:
        raise ValueError("Description vide.")

    tok, modele = _charger()
    lot = tok([texte], return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        sortie = modele.generate(**lot, num_beams=4, max_new_tokens=96)
    anglais = tok.decode(sortie[0], skip_special_tokens=True).strip()

    # CLIP n'utilise que le début du texte ; on retire aussi la ponctuation finale.
    anglais = anglais.rstrip(" .!?;:")[:300]
    if not anglais:
        raise ValueError("La description n'a pas pu être comprise.")
    return anglais
