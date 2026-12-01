"""Contrôles simples : domaine du modèle ajusté, validation des paramètres."""
import re
import unicodedata


def _sans_accents(texte):
    t = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def hors_domaine(texte, mots_du_domaine):
    """
    Vrai si la description ne mentionne aucun mot du domaine d'entraînement
    (le modèle ajusté a appris sur des chaises : ailleurs, rien n'est garanti).
    """
    mots = set(re.findall(r"[a-z]+", _sans_accents(texte)))
    domaine = {_sans_accents(m) for m in mots_du_domaine}
    # Accepte aussi les pluriels simples (« chaises »).
    return not any(m in domaine or m.rstrip("s") in domaine for m in mots)
