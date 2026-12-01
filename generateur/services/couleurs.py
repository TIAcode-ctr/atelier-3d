"""
Traitement des couleurs des objets générés.

Les couleurs prédites par Point-E sont souvent bruitées (taches isolées) et ternes.
Ce module les nettoie, les avive, ou les remplace par une teinte choisie en conservant
les ombres et lumières d'origine. Tout est numérique (numpy/scipy) : testable sans GPU.

Modes :
  brut   couleurs du modèle, sans retouche ;
  auto   mélange modèle de surface / nuage de points, lissage sur la surface, éclat ;
  texte  teinte d'un mot de couleur trouvé dans la description (sinon auto) ;
  perso  teinte choisie (#rrggbb).
"""
import re
import unicodedata

import numpy as np
import scipy.sparse as sp
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from scipy.spatial import cKDTree

MODES = ("auto", "brut", "texte", "perso")
RE_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")

# Mots de couleur français → RGB (0-255). Les expressions de deux mots passent d'abord.
COULEURS_DEUX_MOTS = {
    "bleu marine": (16, 38, 92), "bleu nuit": (14, 28, 70), "bleu ciel": (110, 185, 235),
    "bleu clair": (110, 170, 230), "bleu fonce": (20, 50, 140), "vert clair": (130, 205, 120),
    "vert fonce": (24, 95, 55), "rouge fonce": (140, 20, 30), "gris clair": (190, 194, 202),
    "gris fonce": (80, 85, 95), "rose pale": (245, 200, 215), "jaune pale": (248, 235, 150),
}
COULEURS = {
    "rouge": (205, 40, 45), "bleu": (35, 85, 195), "vert": (50, 150, 85), "jaune": (240, 200, 40),
    "orange": (250, 122, 26), "noir": (35, 38, 45), "blanc": (240, 240, 235), "gris": (140, 145, 155),
    "rose": (235, 130, 170), "violet": (125, 70, 180), "marron": (115, 75, 45), "beige": (222, 200, 160),
    "turquoise": (40, 180, 180), "bordeaux": (110, 20, 40), "dore": (212, 170, 60), "or": (212, 170, 60),
    "argente": (190, 195, 205), "argent": (190, 195, 205), "kaki": (120, 125, 75), "creme": (245, 235, 205),
    "pourpre": (140, 30, 100), "ocre": (200, 140, 40), "cyan": (40, 190, 220), "bois": (170, 118, 70),
}
IRREGULIERS = {"blanche": "blanc", "blanches": "blanc", "violette": "violet", "violettes": "violet",
               "dorée": "dore", "dorees": "dore", "doree": "dore", "argentee": "argente"}


def _sans_accents(texte):
    t = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _canonique(mot):
    if mot in IRREGULIERS:
        return IRREGULIERS[mot]
    for fin in ("es", "s", "e", ""):
        base = mot[: len(mot) - len(fin)] if fin and mot.endswith(fin) else (mot if not fin else None)
        if base and base in COULEURS:
            return base
    return None


def couleur_du_texte(texte):
    """Première couleur citée dans la description : (nom, (r, v, b) 0-255) ou None."""
    mots = re.findall(r"[a-z]+", _sans_accents(texte))
    for i, mot in enumerate(mots):
        base = _canonique(mot)
        if base is None:
            continue
        if i + 1 < len(mots):  # « bleu marine », « vert clair »…
            suite = f"{base} {mots[i + 1]}"
            if suite in COULEURS_DEUX_MOTS:
                return suite, COULEURS_DEUX_MOTS[suite]
        return base, COULEURS[base]
    return None


def hex_vers_rgb01(valeur):
    if not RE_HEX.match(valeur or ""):
        raise ValueError("Couleur invalide : attendu #rrggbb.")
    return np.array([int(valeur[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float64) / 255.0


# --- Opérations -----------------------------------------------------------------------
def _clip01(rgb):
    return np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)


def ameliorer(rgb, saturation=1.25, contraste=1.12, gamma=0.92):
    """Avive : plus de saturation, plus de contraste autour de la médiane, légère éclaircie."""
    hsv = rgb_to_hsv(_clip01(rgb))
    hsv[:, 1] = np.clip(hsv[:, 1] * saturation, 0, 1)
    mediane = np.median(hsv[:, 2])
    hsv[:, 2] = np.clip((hsv[:, 2] - mediane) * contraste + mediane, 0, 1) ** gamma
    return hsv_to_rgb(hsv)


def _adjacence(faces, n):
    f = np.asarray(faces)
    aretes = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(aretes)), (aretes[:, 0], aretes[:, 1])), shape=(n, n)).tocsr()
    a = a + a.T
    a.data[:] = 1.0
    return a


def lisser_sur_maillage(rgb, faces, iterations=3, force=0.6):
    """Moyenne chaque sommet avec ses voisins : supprime les taches isolées."""
    c = _clip01(rgb)
    if len(faces) == 0:
        return c
    a = _adjacence(faces, len(c))
    degre = np.maximum(np.asarray(a.sum(axis=1)).ravel(), 1.0)[:, None]
    for _ in range(iterations):
        c = (1 - force) * c + force * (a @ c) / degre
    return c


def transferer_depuis_nuage(sommets, xyz, rgb, k=8):
    """Couleur de chaque sommet = moyenne pondérée des k points les plus proches du nuage."""
    xyz, rgb = np.asarray(xyz, dtype=np.float64), _clip01(rgb)
    k = max(1, min(k, len(xyz)))
    d, idx = cKDTree(xyz).query(np.asarray(sommets, dtype=np.float64), k=k)
    if k == 1:
        return rgb[idx]
    w = 1.0 / (d + 1e-6)
    w /= w.sum(axis=1, keepdims=True)
    return (rgb[idx] * w[..., None]).sum(axis=1)


def lisser_nuage(xyz, rgb, k=6, force=0.5):
    """Lisse les couleurs d'un nuage de points avec leurs voisins."""
    xyz, rgb = np.asarray(xyz, dtype=np.float64), _clip01(rgb)
    k = max(2, min(k, len(xyz)))
    _, idx = cKDTree(xyz).query(xyz, k=k)
    return (1 - force) * rgb + force * rgb[idx].mean(axis=1)


def recolorer(rgb, cible01):
    """
    Remplace la teinte par `cible01` en gardant le relief lumineux d'origine : les zones
    sombres restent plus sombres, les claires plus claires.
    """
    rgb = _clip01(rgb)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    bas, haut = np.percentile(lum, [10, 90])
    ln = np.clip((lum - bas) / max(haut - bas, 1e-3), 0, 1)
    h, s, v = rgb_to_hsv(np.clip(np.asarray(cible01, dtype=np.float64), 0, 1))
    nv = np.clip(v * (0.64 + 0.62 * ln), 0.05, 1.0)
    hsv = np.stack([np.full_like(ln, h), np.full_like(ln, s), nv], axis=1)
    return hsv_to_rgb(hsv)


def appliquer(mode, hex_perso, texte, nuage_xyz, nuage_rgb, sommets=None, faces=None, rgb_sommets=None,
              melange=0.5, exact=False):
    """
    Applique le mode choisi. Retourne (rgb_nuage, rgb_sommets, mode_effectif, note).
    `rgb_sommets` : couleurs du maillage prédites par le modèle (None s'il n'y a pas de surface).
    `exact` : les couleurs d'origine sont exactes (formes du catalogue) : pas de lissage ni d'éclat,
    « auto » les conserve et « texte » / « perso » repartent de ces couleurs.
    """
    if mode not in MODES:
        raise ValueError(f"Mode de couleur inconnu : {mode}")
    nuage_rgb = _clip01(nuage_rgb)
    a_surface = sommets is not None and rgb_sommets is not None and len(sommets) > 0
    if mode == "brut":
        return nuage_rgb, (_clip01(rgb_sommets) if a_surface else None), "brut", ""

    # Base « auto » : nuage lissé, maillage = mélange modèle + nuage, lissé sur la surface.
    if exact:
        nuage_aut = nuage_rgb
        surface_aut = _clip01(rgb_sommets) if a_surface else None
    else:
        nuage_aut = ameliorer(lisser_nuage(nuage_xyz, nuage_rgb))
        surface_aut = None
        if a_surface:
            modele = _clip01(rgb_sommets)
            depuis_nuage = transferer_depuis_nuage(sommets, nuage_xyz, nuage_rgb)
            brut = (1 - melange) * modele + melange * depuis_nuage
            surface_aut = ameliorer(lisser_sur_maillage(brut, faces))
    if mode == "auto":
        return nuage_aut, surface_aut, "auto", ""

    note = ""
    if mode == "texte":
        trouve = couleur_du_texte(texte)
        if trouve is None:
            return nuage_aut, surface_aut, "auto", "Aucune couleur trouvée dans la description : couleurs automatiques."
        nom, rgb255 = trouve
        cible = np.array(rgb255, dtype=np.float64) / 255.0
        note = f"Couleur du texte appliquée : {nom}."
        mode_eff = "texte"
    else:
        cible = hex_vers_rgb01(hex_perso)
        mode_eff = "perso"
    return (recolorer(nuage_aut, cible), recolorer(surface_aut, cible) if a_surface else None, mode_eff, note)
