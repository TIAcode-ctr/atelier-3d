"""
Catalogue d'objets paramétriques : des formes PARFAITES par construction.

Chaque objet est décrit par des champs de distance signée (primitives arrondies, fondues
entre elles), puis converti en maillage par marching cubes. Le résultat est une surface
continue, lisse et FERMÉE : ni trou, ni fente, ni partie flottante.

Ce n'est pas de l'IA générative : c'est un générateur à règles, utile quand l'objet demandé
est dans la liste (chaise, table, lampe…). Les adjectifs du texte règlent quelques
paramètres (rond, carré, haut, large, 3 ou 4 pieds, accoudoirs, tabouret de bar…).
Repère : z vers le haut, en mètres, posé sur z = 0.
"""
import re
import unicodedata

import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from skimage.measure import marching_cubes

# --- Palette (RGB 0-1) --------------------------------------------------------------------
BOIS = (0.64, 0.44, 0.27)
BOIS_FONCE = (0.42, 0.28, 0.17)
METAL = (0.64, 0.67, 0.72)
NOIR = (0.14, 0.15, 0.18)
TISSU = (0.33, 0.40, 0.55)
ORANGE = (0.98, 0.48, 0.10)
MARINE = (0.10, 0.20, 0.42)
BLANC = (0.93, 0.93, 0.91)
VERT = (0.22, 0.55, 0.35)
TERRE = (0.72, 0.40, 0.24)


# --- Primitives : chaque fonction renvoie f(X, Y, Z) → distance signée (<0 = dedans) ---------
def boite(c, h, r=0.0):
    cx, cy, cz = c
    hx, hy, hz = h

    def f(X, Y, Z):
        qx, qy, qz = np.abs(X - cx) - (hx - r), np.abs(Y - cy) - (hy - r), np.abs(Z - cz) - (hz - r)
        ext = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
        return ext + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0) - r
    return f


def cylindre(c, rayon, demi_h, r=0.0, axe="z"):
    cx, cy, cz = c

    def f(X, Y, Z):
        if axe == "z":
            a, b, h = X - cx, Y - cy, Z - cz
        elif axe == "y":
            a, b, h = X - cx, Z - cz, Y - cy
        else:
            a, b, h = Y - cy, Z - cz, X - cx
        dr = np.hypot(a, b) - (rayon - r)
        dh = np.abs(h) - (demi_h - r)
        return np.minimum(np.maximum(dr, dh), 0) + np.hypot(np.maximum(dr, 0), np.maximum(dh, 0)) - r
    return f


def sphere(c, rayon):
    cx, cy, cz = c
    return lambda X, Y, Z: np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) - rayon


def capsule(c, rayon, demi_h, axe="z"):
    cx, cy, cz = c

    def f(X, Y, Z):
        a, b, h = {"z": (X - cx, Y - cy, Z - cz), "y": (X - cx, Z - cz, Y - cy), "x": (Y - cy, Z - cz, X - cx)}[axe]
        h = h - np.clip(h, -demi_h, demi_h)
        return np.sqrt(a ** 2 + b ** 2 + h ** 2) - rayon
    return f


def tore(c, R, r, axe="z"):
    cx, cy, cz = c

    def f(X, Y, Z):
        if axe == "z":
            a, b, h = X - cx, Y - cy, Z - cz
        else:  # anneau dans le plan XZ, axe y (anses)
            a, b, h = X - cx, Z - cz, Y - cy
        return np.hypot(np.hypot(a, b) - R, h) - r
    return f


def revolution(c, profil, mur=None, fond=0.0):
    """Solide de révolution autour de l'axe z. profil : [(z, rayon)] depuis le bas ; creux ouvert vers le haut si mur."""
    cx, cy, cz = c
    zs, rs = zip(*profil)
    interp = PchipInterpolator(zs, rs)
    haut = zs[-1]

    def f(X, Y, Z):
        zz, rad = Z - cz, np.hypot(X - cx, Y - cy)
        rz = interp(np.clip(zz, zs[0], haut))
        ext = np.maximum(rad - rz, np.maximum(zs[0] - zz, zz - haut))
        if mur is None:
            return ext
        return np.maximum(ext, -np.maximum(rad - (rz - mur), fond - zz))
    return f


def union_lisse(champs, k):
    """Union dont les raccords sont arrondis sur un rayon ~k (k = 0 : union franche)."""
    def f(X, Y, Z):
        d = champs[0](X, Y, Z)
        for g in champs[1:]:
            e = g(X, Y, Z)
            if k <= 0:
                d = np.minimum(d, e)
            else:
                h = np.clip(0.5 + 0.5 * (e - d) / k, 0.0, 1.0)
                d = e * (1 - h) + d * h - k * h * (1 - h)
        return d
    return f


def _pieds(n, rx, ry):
    if n == 3:
        r = max(rx, ry)
        return [(r * np.cos(a), r * np.sin(a)) for a in (np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3)]
    return [(sx * rx, sy * ry) for sx in (-1, 1) for sy in (-1, 1)]


# --- Objets : chacun retourne (parties, raccord_k, bornes) ------------------------------------
# parties : [(nom, couleur, champ)] ; bornes : ((x0, y0, z0), (x1, y1, z1))
def chaise(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    w, d, za, ep = 0.46 * lf, 0.44, 0.45 * hf, 0.04
    n = p.get("pieds", 4)
    parts = [("assise", BOIS, boite((0, 0, za), (w / 2, d / 2, ep / 2), 0.012)),
             ("dossier", BOIS, boite((0, -d / 2 + 0.02, za + 0.04 + 0.24 * hf), (w / 2, 0.02, 0.26 * hf), 0.01))]
    for i, (x, y) in enumerate(_pieds(n, w / 2 - 0.03, d / 2 - 0.03)):
        parts.append((f"pied{i}", BOIS_FONCE, cylindre((x, y, (za - ep / 2) / 2), 0.02, (za - ep / 2) / 2, 0.006)))
    if p.get("accoudoirs"):
        for s in (-1, 1):
            parts.append(("accoudoir", BOIS, boite((s * (w / 2 - 0.01), 0, za + 0.20), (0.02, d / 2 - 0.02, 0.014), 0.01)))
            parts.append(("montant", BOIS_FONCE, boite((s * (w / 2 - 0.01), d / 2 - 0.05, za + 0.10), (0.018, 0.018, 0.10), 0.006)))
    return parts, 0.012, ((-w / 2, -d / 2, 0), (w / 2, d / 2, za + 0.04 + 0.52 * hf))


def fauteuil(p):
    lf, hf = p.get("largeur", 1.0), p.get("hauteur", 1.0)
    w = 0.42 * lf
    parts = [("cadre", TISSU, boite((0, 0, 0.19), (w - 0.02, 0.34, 0.07), 0.03)),
             ("assise", TISSU, boite((0, 0.03, 0.29), (w - 0.10, 0.29, 0.08), 0.05)),
             ("dossier", TISSU, boite((0, -0.30, 0.20 + 0.33 * hf), (w - 0.02, 0.075, 0.30 * hf), 0.055)),
             ("accoudoir", TISSU, boite((-w + 0.06, 0, 0.42), (0.07, 0.34, 0.15), 0.05)),
             ("accoudoir", TISSU, boite((w - 0.06, 0, 0.42), (0.07, 0.34, 0.15), 0.05))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, cylindre((sx * (w - 0.08), sy * 0.27, 0.06), 0.03, 0.06, 0.01)))
    return parts, 0.03, ((-w, -0.38, 0), (w, 0.38, 0.22 + 0.62 * hf))


def tabouret(p):
    bar, hf = p.get("bar", False), p.get("hauteur", 1.0)
    z = (0.72 if bar else 0.45) * (1.0 if bar else hf)
    n = 3 if p.get("pieds") == 3 else 4
    parts = [("assise", BOIS, cylindre((0, 0, z), 0.18, 0.025, 0.012))]
    rpied = 0.105 * (np.sqrt(2) if n == 4 else 1.0)          # distance des pieds à l'axe
    for i, (x, y) in enumerate(_pieds(n, 0.105, 0.105)):
        parts.append((f"pied{i}", METAL if bar else BOIS_FONCE, cylindre((x, y, (z - 0.025) / 2), 0.018, (z - 0.025) / 2, 0.006)))
    if bar:
        parts.append(("repose-pieds", METAL, tore((0, 0, 0.28), rpied, 0.011)))
    return parts, 0.01, ((-0.18, -0.18, 0), (0.18, 0.18, z + 0.025))


def table(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    z = 0.72 * hf
    if p.get("rond"):
        r = 0.45 * lf
        parts = [("plateau", BOIS, cylindre((0, 0, z), r, 0.02, 0.01)),
                 ("pied central", BOIS_FONCE, cylindre((0, 0, z / 2), 0.05, z / 2, 0.01)),
                 ("socle", BOIS_FONCE, cylindre((0, 0, 0.02), 0.22, 0.02, 0.012))]
        return parts, 0.03, ((-r, -r, 0), (r, r, z + 0.02))
    wx, wy = (0.36, 0.36) if p.get("carre") else (0.45 * lf, 0.30 * lf)
    parts = [("plateau", BOIS, boite((0, 0, z), (wx, wy, 0.02), 0.01))]
    for i, (x, y) in enumerate(_pieds(p.get("pieds", 4), wx - 0.06, wy - 0.06)):
        parts.append((f"pied{i}", BOIS_FONCE, boite((x, y, (z - 0.02) / 2), (0.025, 0.025, (z - 0.02) / 2), 0.008)))
    return parts, 0.012, ((-wx, -wy, 0), (wx, wy, z + 0.02))


def table_basse(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    z = 0.40 * hf
    if p.get("rond"):
        r = 0.40 * lf
        parts = [("plateau", BOIS, cylindre((0, 0, z), r, 0.02, 0.01)),
                 ("pied central", BOIS_FONCE, cylindre((0, 0, z / 2), 0.06, z / 2, 0.01)),
                 ("socle", BOIS_FONCE, cylindre((0, 0, 0.015), 0.20, 0.015, 0.01))]
        return parts, 0.03, ((-r, -r, 0), (r, r, z + 0.02))
    wx, wy = (0.30, 0.30) if p.get("carre") else (0.42 * lf, 0.25 * lf)
    parts = [("plateau", BOIS, boite((0, 0, z), (wx, wy, 0.02), 0.01)),
             ("étagère", BOIS_FONCE, boite((0, 0, 0.12), (wx - 0.03, wy - 0.03, 0.012), 0.006))]
    for i, (x, y) in enumerate(_pieds(4, wx - 0.04, wy - 0.04)):
        parts.append((f"pied{i}", BOIS_FONCE, boite((x, y, (z - 0.02) / 2), (0.022, 0.022, (z - 0.02) / 2), 0.008)))
    return parts, 0.01, ((-wx, -wy, 0), (wx, wy, z + 0.02))


def bureau(p):
    lf, hf = p.get("largeur", 1.0), p.get("hauteur", 1.0)
    z, wx = 0.74 * hf, 0.60 * lf
    parts = [("plateau", BOIS, boite((0, 0, z), (wx, 0.30, 0.02), 0.01)),
             ("caisson", BOIS_FONCE, boite((-wx + 0.17, 0, (z - 0.02) / 2), (0.16, 0.27, (z - 0.02) / 2), 0.008)),
             ("panneau", BOIS_FONCE, boite((wx - 0.03, 0, (z - 0.02) / 2), (0.018, 0.27, (z - 0.02) / 2), 0.006)),
             ("poignée", METAL, boite((-wx + 0.17, 0.275, z - 0.12), (0.05, 0.010, 0.008), 0.004))]
    return parts, 0.008, ((-wx, -0.30, 0), (wx, 0.30, z + 0.02))


def canape(p):
    lf = p.get("largeur", 1.0)
    w = 0.90 * lf
    parts = [("base", TISSU, boite((0, 0, 0.22), (w, 0.42, 0.13), 0.05)),
             ("assise", TISSU, boite((0, 0.05, 0.38), (w - 0.20, 0.34, 0.07), 0.05)),
             ("dossier", TISSU, boite((0, -0.34, 0.52), (w, 0.095, 0.25), 0.06)),
             ("accoudoir", TISSU, boite((-w + 0.10, 0, 0.40), (0.10, 0.42, 0.20), 0.06)),
             ("accoudoir", TISSU, boite((w - 0.10, 0, 0.40), (0.10, 0.42, 0.20), 0.06))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, cylindre((sx * (w - 0.12), sy * 0.33, 0.045), 0.03, 0.045, 0.01)))
    return parts, 0.025, ((-w, -0.44, 0), (w, 0.44, 0.78))


def lit(p):
    lf = p.get("largeur", 1.0)
    w = 0.75 * lf
    parts = [("cadre", BOIS, boite((0, 0, 0.19), (w, 1.0, 0.06), 0.01)),
             ("matelas", BLANC, boite((0, 0.04, 0.33), (w - 0.03, 0.94, 0.09), 0.05)),
             ("tête de lit", BOIS_FONCE, boite((0, -1.0, 0.55), (w + 0.03, 0.04, 0.38), 0.02)),
             ("oreiller", TISSU, boite((0, -0.68, 0.46), (0.30, 0.15, 0.045), 0.04))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, cylindre((sx * (w - 0.04), sy * 0.96, 0.065), 0.035, 0.065, 0.01)))
    return parts, 0.015, ((-w - 0.03, -1.04, 0), (w + 0.03, 1.0, 0.93))


def etagere(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    h, w = 1.8 * hf, 0.40 * lf
    parts = [("montant", BOIS_FONCE, boite((s * w, 0, h / 2), (0.015, 0.15, h / 2), 0.005)) for s in (-1, 1)]
    for z in np.linspace(0.02, h - 0.02, 5):
        parts.append(("planche", BOIS, boite((0, 0, z), (w, 0.15, 0.015), 0.005)))
    return parts, 0.0, ((-w - 0.015, -0.15, 0), (w + 0.015, 0.15, h))


def armoire(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    h, w = 1.9 * hf, 0.50 * lf
    parts = [("corps", BOIS, boite((0, 0, h / 2 + 0.03), (w, 0.275, h / 2 - 0.03), 0.012)),
             ("socle", BOIS_FONCE, boite((0, 0, 0.03), (w - 0.02, 0.26, 0.03), 0.005))]
    for s in (-1, 1):
        parts.append(("poignée", METAL, capsule((s * 0.06, 0.29, h / 2 + 0.03), 0.012, 0.09)))
    return parts, 0.0, ((-w, -0.275, 0), (w, 0.30, h + 0.03))


def lampe(p):
    hf = p.get("hauteur", 1.0)
    parts = [("base", NOIR, cylindre((0, 0, 0.015), 0.11, 0.015, 0.008)),
             ("tige", METAL, cylindre((0, 0, 0.23 * hf), 0.012, 0.22 * hf)),
             ("abat-jour", ORANGE, revolution((0, 0, 0.40 * hf), [(0, 0.075), (0.09, 0.115), (0.18, 0.135)])),
             ("ampoule", BLANC, sphere((0, 0, 0.40 * hf), 0.04))]
    return parts, 0.012, ((-0.14, -0.14, 0), (0.14, 0.14, 0.58 * hf))


def lampadaire(p):
    hf = p.get("hauteur", 1.0)
    h = 1.5 * hf
    parts = [("base", NOIR, cylindre((0, 0, 0.015), 0.16, 0.015, 0.008)),
             ("tige", METAL, cylindre((0, 0, h / 2), 0.014, h / 2)),
             ("abat-jour", ORANGE, revolution((0, 0, h - 0.03), [(0, 0.10), (0.10, 0.15), (0.22, 0.17)]))]
    return parts, 0.012, ((-0.18, -0.18, 0), (0.18, 0.18, h + 0.19))


def vase(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    if p.get("elance"):
        hf, lf = hf * 1.35, lf * 0.8
    profil = [(0, 0.050 * lf), (0.04 * hf, 0.080 * lf), (0.11 * hf, 0.095 * lf), (0.19 * hf, 0.070 * lf),
              (0.25 * hf, 0.045 * lf), (0.285 * hf, 0.050 * lf), (0.30 * hf, 0.058 * lf)]
    r = 0.10 * lf
    return [("vase", MARINE, revolution((0, 0, 0), profil, mur=0.010, fond=0.016))], 0.0, ((-r, -r, 0), (r, r, 0.30 * hf))


def tasse(p):
    parts = [("tasse", BLANC, revolution((0, 0, 0), [(0, 0.040), (0.09, 0.048)], mur=0.006, fond=0.010)),
             ("anse", BLANC, tore((0.076, 0, 0.05), 0.028, 0.006, axe="y"))]
    return parts, 0.004, ((-0.05, -0.05, 0), (0.11, 0.05, 0.09))


def bol(p):
    prof = [(0, 0.040), (0.010, 0.060), (0.030, 0.095), (0.055, 0.118), (0.070, 0.125)]
    return [("bol", BLANC, revolution((0, 0, 0), prof, mur=0.009, fond=0.012))], 0.0, ((-0.13, -0.13, 0), (0.13, 0.13, 0.07))


def verre(p):
    return [("verre", (0.78, 0.88, 0.95), revolution((0, 0, 0), [(0, 0.030), (0.12, 0.037)], mur=0.005, fond=0.010))], 0.0, \
        ((-0.04, -0.04, 0), (0.04, 0.04, 0.12))


def bouteille(p):
    prof = [(0, 0.040), (0.02, 0.045), (0.16, 0.045), (0.20, 0.040), (0.24, 0.018), (0.28, 0.014), (0.30, 0.016), (0.31, 0.014)]
    return [("bouteille", VERT, revolution((0, 0, 0), prof))], 0.0, ((-0.05, -0.05, 0), (0.05, 0.05, 0.31))


def boite_(p):
    s = 0.15 * p.get("largeur", 1.0)
    return [("boîte", BOIS, boite((0, 0, s), (s, s, s), 0.012))], 0.0, ((-s, -s, 0), (s, s, 2 * s))


def sphere_(p):
    return [("sphère", ORANGE, sphere((0, 0, 0.15), 0.15))], 0.0, ((-0.15, -0.15, 0), (0.15, 0.15, 0.30))


def robot(p):
    hf = p.get("hauteur", 1.0)
    parts = [("torse", BLANC, boite((0, 0, 0.60), (0.15, 0.09, 0.20), 0.04)),
             ("bassin", METAL, boite((0, 0, 0.40), (0.12, 0.08, 0.04), 0.02)),
             ("cou", METAL, cylindre((0, 0, 0.83), 0.03, 0.035)),
             ("tête", BLANC, boite((0, 0, 0.95), (0.11, 0.10, 0.10), 0.04)),
             ("antenne", METAL, capsule((0, 0, 1.09), 0.008, 0.04)),
             ("balise", ORANGE, sphere((0, 0, 1.15), 0.022))]
    for s in (-1, 1):
        parts += [("œil", ORANGE, sphere((s * 0.04, 0.095, 0.97), 0.020)),
                  ("bras", BLANC, capsule((s * 0.17, 0, 0.58), 0.035, 0.15)),
                  ("main", METAL, sphere((s * 0.17, 0, 0.37), 0.045)),
                  ("jambe", BLANC, capsule((s * 0.07, 0, 0.22), 0.04, 0.14)),
                  ("pied", ORANGE, boite((s * 0.07, 0.03, 0.025), (0.05, 0.08, 0.025), 0.015))]
    return parts, 0.012, ((-0.23, -0.11, 0), (0.23, 0.13, 1.20))


def robot_roues(p):
    parts = [("châssis", BLANC, boite((0, 0, 0.115), (0.22, 0.15, 0.045), 0.02)),
             ("plateau", METAL, boite((0, 0, 0.185), (0.16, 0.12, 0.025), 0.015)),
             ("capteur", ORANGE, sphere((0, 0.125, 0.235), 0.032)),
             ("lidar", ORANGE, cylindre((-0.05, -0.03, 0.222), 0.045, 0.014, 0.006)),
             ("antenne", METAL, capsule((0.10, -0.07, 0.26), 0.006, 0.05))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("roue", NOIR, cylindre((sx * 0.19, sy * 0.165, 0.065), 0.065, 0.025, 0.008, axe="y")))
    return parts, 0.01, ((-0.25, -0.20, 0), (0.25, 0.20, 0.34))


def bras_robot(p):
    parts = [("base", NOIR, cylindre((0, 0, 0.03), 0.12, 0.03, 0.01)),
             ("tourelle", ORANGE, cylindre((0, 0, 0.12), 0.08, 0.06, 0.012)),
             ("articulation", METAL, sphere((0, 0, 0.20), 0.06)),
             ("bras", ORANGE, capsule((0, 0, 0.38), 0.04, 0.14)),
             ("coude", METAL, sphere((0, 0, 0.58), 0.05)),
             ("avant-bras", ORANGE, capsule((0.175, 0, 0.58), 0.035, 0.175, axe="x")),
             ("poignet", METAL, sphere((0.36, 0, 0.58), 0.042)),
             ("paume", NOIR, boite((0.41, 0, 0.58), (0.025, 0.05, 0.032), 0.01)),
             ("doigt", METAL, boite((0.48, 0.04, 0.58), (0.045, 0.010, 0.016), 0.005)),
             ("doigt", METAL, boite((0.48, -0.04, 0.58), (0.045, 0.010, 0.016), 0.005))]
    return parts, 0.01, ((-0.12, -0.12, 0), (0.53, 0.12, 0.66))


# --- Nouveaux objets (mêmes conventions : z vers le haut, posé sur z = 0) -----------------------
def commode(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    h, w, d = 0.85 * hf, 0.50 * lf, 0.24
    parts = [("corps", BOIS, boite((0, 0, h / 2 + 0.04), (w, d, h / 2), 0.012)),
             ("socle", BOIS_FONCE, boite((0, 0, 0.035), (w - 0.03, d - 0.02, 0.035), 0.006))]
    for z in np.linspace(0.20, h - 0.14, 3):
        parts.append(("tiroir", BOIS_FONCE, boite((0, d + 0.004, z), (w - 0.04, 0.012, 0.105), 0.005)))
        parts.append(("poignée", METAL, capsule((0, d + 0.02, z), 0.009, 0.045, axe="x")))
    return parts, 0.008, ((-w, -d, 0), (w, d + 0.03, h + 0.04))


def chevet(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    h, w, d = 0.55 * hf, 0.24 * lf, 0.20
    parts = [("corps", BOIS, boite((0, 0, h / 2 + 0.035), (w, d, h / 2), 0.010)),
             ("socle", BOIS_FONCE, boite((0, 0, 0.02), (w - 0.02, d - 0.02, 0.02), 0.006))]
    for z in (0.20, 0.40):
        parts.append(("tiroir", BOIS_FONCE, boite((0, d + 0.004, z), (w - 0.03, 0.010, 0.080), 0.005)))
        parts.append(("poignée", METAL, capsule((0, d + 0.018, z), 0.008, 0.030, axe="x")))
    return parts, 0.008, ((-w, -d, 0), (w, d + 0.028, h + 0.035))


def banc(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    z, w = 0.45 * hf, 0.65 * lf
    parts = [("assise", BOIS, boite((0, 0, z), (w, 0.20, 0.025), 0.010))]
    for s in (-1, 1):
        parts.append(("pied", BOIS_FONCE, boite((s * (w - 0.05), 0, z / 2), (0.03, 0.17, z / 2), 0.006)))
        parts.append(("montant", BOIS_FONCE, boite((s * (w - 0.05), -0.17, z + 0.22), (0.03, 0.02, 0.22), 0.006)))
    parts.append(("dossier", BOIS, boite((0, -0.17, z + 0.40), (w, 0.02, 0.06), 0.006)))
    return parts, 0.010, ((-w, -0.19, 0), (w, 0.20, z + 0.46))


def pouf(p):
    lf = p.get("largeur", 1.0)
    r = 0.22 * lf
    if p.get("carre"):
        parts = [("assise", TISSU, boite((0, 0, 0.20), (r, r, 0.20), 0.06)),
                 ("base", BOIS_FONCE, boite((0, 0, 0.02), (r * 0.75, r * 0.75, 0.02), 0.008))]
        return parts, 0.02, ((-r, -r, 0), (r, r, 0.40))
    parts = [("assise", TISSU, cylindre((0, 0, 0.20), r, 0.20, 0.06)),
             ("base", BOIS_FONCE, cylindre((0, 0, 0.02), r * 0.75, 0.02, 0.008))]
    return parts, 0.02, ((-r, -r, 0), (r, r, 0.40))


def coffre(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    w, h, d = 0.45 * lf, 0.40 * hf, 0.28
    parts = [("coffre", BOIS, boite((0, 0, h / 2 + 0.02), (w, d, h / 2), 0.014)),
             ("couvercle", BOIS_FONCE, boite((0, 0, h + 0.045), (w + 0.012, d + 0.012, 0.03), 0.012)),
             ("serrure", METAL, boite((0, d + 0.01, h + 0.02), (0.03, 0.02, 0.045), 0.006))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, boite((sx * (w - 0.06), sy * (d - 0.06), 0.02), (0.03, 0.03, 0.02), 0.005)))
    return parts, 0.010, ((-w - 0.012, -d - 0.012, 0), (w + 0.012, d + 0.03, h + 0.075))


def miroir(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    h, w = 1.45 * hf, 0.30 * lf
    parts = [("cadre", BOIS_FONCE, boite((0, 0, h / 2 + 0.03), (w, 0.025, h / 2), 0.010)),
             ("glace", (0.78, 0.88, 0.95), boite((0, 0.028, h / 2 + 0.03), (w - 0.05, 0.006, h / 2 - 0.06), 0.004)),
             ("pied", BOIS_FONCE, boite((0, 0.02, 0.025), (w, 0.05, 0.025), 0.006))]
    return parts, 0.010, ((-w, -0.03, 0), (w, 0.07, h + 0.03))


def horloge(p):
    hf = p.get("hauteur", 1.0)
    r, h = 0.10 * hf, 0.12 * hf
    parts = [("boîtier", METAL, cylindre((0, 0, h), r, 0.035, 0.010, axe="y")),
             ("cadran", BLANC, cylindre((0, 0.037, h), r - 0.015, 0.006, 0.003, axe="y")),
             ("aiguille", NOIR, boite((0, 0.045, h + 0.02), (0.005, 0.004, r - 0.02), 0.002)),
             ("aiguille", NOIR, boite((0.02, 0.045, h), (r - 0.03, 0.004, 0.005), 0.002))]
    for s in (-1, 1):
        parts.append(("cloche", ORANGE, sphere((s * 0.06 * hf, 0, h + r * 0.95), 0.026 * hf)))
        parts.append(("pied", NOIR, boite((s * 0.04 * hf, 0, 0.025), (0.018, 0.03, 0.025), 0.005)))
    return parts, 0.008, ((-r, -0.04, 0), (r, 0.05, h + r + 0.03))


def plante(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    h, rp = 0.80 * hf, 0.13 * lf
    parts = [("pot", TERRE, revolution((0, 0, 0), [(0, rp * 0.78), (0.03, rp * 0.9), (0.18 * hf, rp)], mur=0.018, fond=0.018)),
             ("tige", VERT, capsule((0, 0, h * 0.47), 0.012 * lf, h * 0.46))]
    for dx, dy, dz, rr in ((0.09, 0.0, 0.56, 0.075), (-0.075, 0.02, 0.63, 0.070),
                           (0.015, -0.07, 0.50, 0.065), (0.0, 0.08, 0.68, 0.070),
                           (0.0, 0.0, 0.76, 0.080)):
        parts.append(("feuille", VERT, sphere((dx * lf, dy * lf, dz * hf), rr * lf)))
    return parts, 0.015, ((-0.18, -0.18, 0), (0.18, 0.18, 0.86))


def ecran(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    w, zc, hz = 0.28 * lf, 0.60 * hf, 0.18 * hf
    parts = [("socle", NOIR, boite((0, 0, 0.012), (0.16 * lf, 0.10, 0.012), 0.008)),
             ("pied", METAL, boite((0, 0, 0.24 * hf), (0.022, 0.022, 0.24 * hf), 0.005)),
             ("écran", NOIR, boite((0, 0, zc), (w, 0.022, hz), 0.014)),
             ("dalle", (0.06, 0.08, 0.14), boite((0, 0.024, zc), (w - 0.03, 0.006, hz - 0.03), 0.004))]
    return parts, 0.010, ((-w, -0.10, 0), (w, 0.10, zc + hz + 0.02))


def chaise_bureau(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    z = 0.48 * hf
    parts = [("assise", TISSU, boite((0, 0, z + 0.04), (0.24 * lf, 0.22, 0.035), 0.03)),
             ("dossier", TISSU, boite((0, -0.21, z + 0.26), (0.21 * lf, 0.03, 0.20), 0.04)),
             ("colonne", METAL, cylindre((0, 0, (z + 0.02) / 2), 0.026, (z + 0.02) / 2, 0.006))]
    for s in (-1, 1):
        parts.append(("bras", METAL, capsule((s * 0.11 * lf, 0, 0.09), 0.020, 0.11 * lf, axe="x")))
        parts.append(("roue", NOIR, sphere((s * 0.22 * lf, 0, 0.04), 0.04)))
        parts.append(("bras", METAL, capsule((0, s * 0.11 * lf, 0.09), 0.020, 0.11 * lf, axe="y")))
        parts.append(("roue", NOIR, sphere((0, s * 0.22 * lf, 0.04), 0.04)))
    return parts, 0.010, ((-0.28 * lf, -0.28 * lf, 0), (0.28 * lf, 0.28 * lf, z + 0.47))


def buffet(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    h, w, d = 0.90 * hf, 0.55 * lf, 0.24
    parts = [("corps", BOIS, boite((0, 0, h / 2 + 0.045), (w, d, h / 2), 0.012)),
             ("socle", BOIS_FONCE, boite((0, 0, 0.035), (w - 0.03, d - 0.02, 0.035), 0.006)),
             ("dessus", BOIS_FONCE, boite((0, 0, h + 0.055), (w + 0.02, d + 0.02, 0.025), 0.008))]
    for s in (-1, 1):
        parts.append(("porte", BOIS_FONCE, boite((s * w / 2, d + 0.004, h / 2 + 0.045), (w / 2 - 0.03, 0.010, h / 2 - 0.05), 0.006)))
        parts.append(("poignée", METAL, capsule((s * 0.06, d + 0.02, h / 2 + 0.045), 0.008, 0.04)))
    return parts, 0.010, ((-w - 0.02, -d - 0.02, 0), (w + 0.02, d + 0.03, h + 0.08))


def casserole(p):
    r = 0.13 * p.get("largeur", 1.0)
    parts = [("casserole", METAL, revolution((0, 0, 0), [(0, r * 0.75), (0.02, r * 0.85), (0.06, r), (0.16, r)], mur=0.008, fond=0.018))]
    for s in (-1, 1):
        parts.append(("poignée", NOIR, capsule((s * (r + 0.02), 0, 0.13), 0.012, 0.05, axe="x")))
    return parts, 0.006, ((-r - 0.08, -r, 0), (r + 0.08, r, 0.16))


# --- Fabriques génériques pour le grand catalogue -------------------------------------------
def _caisson(p, h, w, d, portes=0, tiroirs=0, pieds=0.04, couleur=BOIS, facade=BOIS_FONCE):
    h *= p.get("hauteur", 1.0)
    w *= p.get("largeur", 1.0)
    d *= p.get("largeur", 1.0)
    hw, hd = w / 2, d / 2
    z0 = pieds if pieds > 0 else 0.0
    parts = [("corps", couleur, boite((0, 0, z0 + h / 2), (hw, hd, h / 2), 0.012))]
    if pieds > 0:
        parts.append(("socle", facade, boite((0, 0, (pieds + 0.015) / 2), (hw - 0.02, hd - 0.02, (pieds + 0.015) / 2), 0.006)))
    if tiroirs:
        for i in range(tiroirs):
            z = z0 + h * (i + 0.5) / tiroirs
            demi = max(h / (2 * tiroirs) - 0.012, 0.02)
            parts.append(("tiroir", facade, boite((0, hd + 0.008, z), (hw - 0.03, 0.015, demi), 0.005)))
            parts.append(("poignée", METAL, capsule((0, hd + 0.026, z), 0.009, min(0.05, hw / 4), axe="x")))
    elif portes:
        for i in range(portes):
            x = -hw + w * (i + 0.5) / portes
            parts.append(("porte", facade, boite((x, hd + 0.008, z0 + h / 2), (w / (2 * portes) - 0.015, 0.015, h / 2 - 0.05), 0.006)))
            sx = 0.04 if i % 2 == 0 else -0.04
            parts.append(("poignée", METAL, capsule((x + sx, hd + 0.026, z0 + h / 2), 0.008, 0.045)))
    return parts, 0.010, ((-hw, -hd, 0), (hw, hd + 0.04, z0 + h))


def _table_dim(p, z, w, d, ep=0.04, rond=False, couleur=BOIS, pied_couleur=BOIS_FONCE):
    z *= p.get("hauteur", 1.0)
    w *= p.get("largeur", 1.0)
    d *= p.get("largeur", 1.0)
    if rond:
        r = w / 2
        parts = [("plateau", couleur, cylindre((0, 0, z), r, ep / 2, 0.01)),
                 ("pied central", pied_couleur, cylindre((0, 0, z / 2), 0.05, z / 2, 0.008)),
                 ("socle", pied_couleur, cylindre((0, 0, 0.02), 0.22, 0.02, 0.01))]
        return parts, 0.02, ((-r, -r, 0), (r, r, z + ep / 2))
    parts = [("plateau", couleur, boite((0, 0, z), (w / 2, d / 2, ep / 2), 0.01))]
    hleg = z - ep / 2 + 0.02
    for x in (-w / 2 + 0.06, w / 2 - 0.06):
        for y in (-d / 2 + 0.06, d / 2 - 0.06):
            parts.append(("pied", pied_couleur, boite((x, y, hleg / 2), (0.03, 0.03, hleg / 2), 0.006)))
    return parts, 0.012, ((-w / 2, -d / 2, 0), (w / 2, d / 2, z + ep / 2))


def _siege_dim(p, z, w, d, dossier_h=0.40, accoudoirs=False, couleur=TISSU, pied_couleur=BOIS_FONCE):
    z *= p.get("hauteur", 1.0)
    w *= p.get("largeur", 1.0)
    d *= p.get("largeur", 1.0)
    parts = [("assise", couleur, boite((0, 0, z), (w / 2, d / 2, 0.03), 0.012))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", pied_couleur, boite((sx * (w / 2 - 0.04), sy * (d / 2 - 0.04), z / 2), (0.024, 0.024, z / 2), 0.006)))
    if dossier_h > 0:
        parts.append(("dossier", couleur, boite((0, -d / 2 + 0.02, z + dossier_h / 2), (w / 2, 0.025, dossier_h / 2), 0.015)))
    if accoudoirs:
        for s in (-1, 1):
            parts.append(("accoudoir", couleur, boite((s * (w / 2 - 0.015), 0, z + 0.20), (0.02, d / 2 - 0.02, 0.018), 0.01)))
            parts.append(("montant", pied_couleur, boite((s * (w / 2 - 0.015), d / 2 - 0.04, z + 0.10), (0.016, 0.016, 0.10), 0.005)))
    return parts, 0.012, ((-w / 2, -d / 2, 0), (w / 2, d / 2, z + dossier_h + 0.03))


def _canape_dim(p, w):
    w *= p.get("largeur", 1.0)
    parts = [("base", TISSU, boite((0, 0, 0.22), (w / 2, 0.42, 0.13), 0.05)),
             ("assise", TISSU, boite((0, 0.05, 0.38), (w / 2 - 0.20, 0.34, 0.07), 0.05)),
             ("dossier", TISSU, boite((0, -0.34, 0.52), (w / 2, 0.095, 0.25), 0.06)),
             ("accoudoir", TISSU, boite((-w / 2 + 0.10, 0, 0.40), (0.10, 0.42, 0.20), 0.06)),
             ("accoudoir", TISSU, boite((w / 2 - 0.10, 0, 0.40), (0.10, 0.42, 0.20), 0.06))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, cylindre((sx * (w / 2 - 0.12), sy * 0.33, 0.045), 0.03, 0.045, 0.01)))
    return parts, 0.025, ((-w / 2, -0.44, 0), (w / 2, 0.44, 0.78))


def _lit_dim(p, w):
    w *= p.get("largeur", 1.0)
    parts = [("cadre", BOIS, boite((0, 0, 0.19), (w, 1.0, 0.06), 0.01)),
             ("matelas", BLANC, boite((0, 0.04, 0.33), (w - 0.03, 0.94, 0.09), 0.05)),
             ("tête de lit", BOIS_FONCE, boite((0, -1.0, 0.55), (w + 0.03, 0.04, 0.38), 0.02)),
             ("oreiller", TISSU, boite((0, -0.68, 0.46), (0.30, 0.15, 0.045), 0.04))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, cylindre((sx * (w - 0.04), sy * 0.96, 0.065), 0.035, 0.065, 0.01)))
    return parts, 0.015, ((-w - 0.03, -1.04, 0), (w + 0.03, 1.0, 0.93))


def _etagere_dim(p, h, w, d, planches):
    h *= p.get("hauteur", 1.0)
    w *= p.get("largeur", 1.0)
    parts = [("montant", BOIS_FONCE, boite((s * w / 2, 0, h / 2), (0.02, d / 2, h / 2), 0.005)) for s in (-1, 1)]
    for z in np.linspace(0.02, h - 0.02, planches):
        parts.append(("planche", BOIS, boite((0, 0, z), (w / 2 + 0.015, d / 2, 0.015), 0.005)))
    return parts, 0.0, ((-w / 2 - 0.02, -d / 2, 0), (w / 2 + 0.02, d / 2, h))


def _contenant_dim(profile, couleur, mur=0.008, fond=0.015, cap=None):
    parts = [("contenant", couleur, revolution((0, 0, 0), profile, mur=mur, fond=fond))]
    r = max(rr for _, rr in profile)
    top = profile[-1][0]
    if cap is not None:
        ccol, ch, cr = cap
        parts.append(("couvercle", ccol, cylindre((0, 0, top), cr, ch / 2, 0.004)))
        top += ch / 2
    return parts, 0.008, ((-r, -r, 0), (r, r, top))


def _flacon_dim(profile, couleur, cap_couleur, cap_h, cap_r):
    parts = [("flacon", couleur, revolution((0, 0, 0), profile))]
    top = profile[-1][0]
    parts.append(("bouchon", cap_couleur, cylindre((0, 0, top + cap_h / 2 - 0.005), cap_r, cap_h / 2, 0.004)))
    return parts, 0.006, ((-cap_r, -cap_r, 0), (cap_r, cap_r, top + cap_h - 0.005))


def _lampe_dim(p, base_r, h, shade_profile, shade_color=ORANGE):
    h *= p.get("hauteur", 1.0)
    parts = [("base", NOIR, cylindre((0, 0, 0.015), base_r, 0.015, 0.006)),
             ("tige", METAL, cylindre((0, 0, h / 2), 0.012, h / 2)),
             ("abat-jour", shade_color, revolution((0, 0, h), shade_profile))]
    top = max(rr for _, rr in shade_profile)
    parts.append(("ampoule", BLANC, sphere((0, 0, h + 0.03), 0.04)))
    return parts, 0.012, ((-max(base_r, top), -max(base_r, top), 0), (max(base_r, top), max(base_r, top), h + shade_profile[-1][0] + 0.02))


def _ecran_dim(p, w, h, nom="écran"):
    w *= p.get("largeur", 1.0)
    h *= p.get("hauteur", 1.0)
    hw, hh = w / 2, h / 2
    zc = 0.42 + hh
    parts = [("socle", NOIR, boite((0, 0, 0.012), (hw * 0.6, 0.10, 0.012), 0.008)),
             ("pied", METAL, boite((0, 0, 0.23), (0.022, 0.022, 0.23), 0.005)),
             (nom, NOIR, boite((0, 0, zc), (hw, 0.022, hh), 0.014)),
             ("dalle", (0.06, 0.08, 0.14), boite((0, 0.024, zc), (hw - 0.03, 0.006, hh - 0.03), 0.004))]
    return parts, 0.010, ((-hw, -0.10, 0), (hw, 0.10, zc + hh + 0.02))


def _vehicule_dim(p, L, W, H, couleur=ORANGE, vitres=True):
    L *= p.get("largeur", 1.0)
    W *= p.get("largeur", 1.0)
    H *= p.get("hauteur", 1.0)
    r = 0.15
    corps_haut = 0.55 * H
    parts = [("châssis", couleur, boite((0, 0, (0.18 + corps_haut) / 2), (L / 2, W / 2, (corps_haut - 0.18) / 2), 0.03)),
             ("cabine", couleur, boite((-0.04 * L, 0, 0.75 * H), (L * 0.32, W / 2 - 0.04, H * 0.25), 0.03))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("roue", NOIR, cylindre((sx * (L / 2 - 0.24), sy * (W / 2 - 0.02), r), r, 0.04, 0.008, axe="y")))
    if vitres:
        for sy in (-1, 1):
            parts.append(("vitre", (0.55, 0.72, 0.85), boite((-0.04 * L, sy * (W / 2 - 0.03), 0.78 * H), (L * 0.24, 0.012, H * 0.13), 0.004)))
    return parts, 0.012, ((-L / 2, -W / 2 - 0.02, 0), (L / 2, W / 2 + 0.02, H))


def _sac_dim(p, l, h, d, anse=True):
    l *= p.get("largeur", 1.0)
    h *= p.get("hauteur", 1.0)
    parts = [("sac", TISSU if h > 0.35 else MARINE, boite((0, 0, h / 2), (l / 2, d / 2, h / 2), 0.03))]
    if anse:
        parts.append(("anse", BOIS_FONCE, tore((0, 0, h), l / 3, 0.012, axe="y")))
    return parts, 0.012, ((-l / 2, -d / 2, 0), (l / 2, d / 2, h + l / 3 + 0.012))


def _chaussure_dim(p, L, W, H, couleur=NOIR):
    L *= p.get("largeur", 1.0)
    W *= p.get("largeur", 1.0)
    H *= p.get("hauteur", 1.0)
    parts = [("semelle", BLANC, boite((0, 0, 0.015), (L / 2, W / 2, 0.015), 0.01)),
             ("dessus", couleur, boite((0.01, 0, 0.02 + H / 2), (L / 2 - 0.02, W / 2 - 0.01, H / 2), 0.02)),
             ("bout", couleur, sphere((L / 2 - 0.06, 0, 0.05 + H * 0.25), W / 2 * 0.9))]
    return parts, 0.015, ((-L / 2, -W / 2, 0), (L / 2, W / 2, 0.02 + H + 0.02))


def bibliotheque(p):
    return _etagere_dim(p, 1.8, 0.8, 0.30, 5)


def vitrine(p):
    return _caisson(p, 1.7, 0.8, 0.35, portes=2, facade=(0.70, 0.82, 0.90))


def dressoir(p):
    return _caisson(p, 0.85, 1.2, 0.45, portes=3)


def meuble_tv(p):
    return _caisson(p, 0.45, 1.2, 0.40, tiroirs=2)


def meuble_chaussures(p):
    return _caisson(p, 0.60, 0.80, 0.30, portes=2)


def console(p):
    return _table_dim(p, 0.80, 1.0, 0.30)


def secretaire(p):
    return _caisson(p, 0.75, 0.9, 0.45, tiroirs=3)


def casier(p):
    return _caisson(p, 1.5, 0.8, 0.35, portes=4)


def coffre_fort(p):
    parts, k, (lo, hi) = _caisson(p, 0.6, 0.5, 0.45, portes=1)
    hd = 0.225 * p.get("largeur", 1.0)
    h = 0.6 * p.get("hauteur", 1.0)
    parts.append(("molette", METAL, cylindre((0, hd + 0.02, h / 2), 0.06, 0.012, 0.005, axe="y")))
    return parts, k, ((-0.25 * p.get("largeur", 1.0), -hd, 0), (0.25 * p.get("largeur", 1.0), hd + 0.032, h))


def bureau_angle(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    z, w, d = 0.74 * hf, 1.2 * lf, 0.55 * lf
    parts = [("plateau", BOIS, boite((0, 0, z), (w / 2, d / 2, 0.02), 0.01)),
             ("plateau", BOIS, boite((w / 2 - d / 2, d / 2, z), (d / 2, d / 2, 0.02), 0.01))]
    hleg = z - 0.02 + 0.02
    for x in (-w / 2 + 0.06, w / 2 - 0.06):
        for y in (-d / 2 + 0.06, d / 2 - 0.06):
            parts.append(("pied", BOIS_FONCE, boite((x, y, hleg / 2), (0.03, 0.03, hleg / 2), 0.006)))
    for x in (w / 2 - d + 0.06, w / 2 - 0.06):
        parts.append(("pied", BOIS_FONCE, boite((x, d - 0.06, hleg / 2), (0.03, 0.03, hleg / 2), 0.006)))
    return parts, 0.012, ((-w / 2, -d / 2, 0), (w / 2, d, z + 0.02))


def bureau_debout(p):
    return _table_dim(p, 1.05, 1.2, 0.6)


def table_a_langer(p):
    parts, k, (lo, hi) = _caisson(p, 0.85, 0.9, 0.5, tiroirs=2)
    h = 0.85 * p.get("hauteur", 1.0)
    parts.append(("matelas", BLANC, boite((0, 0, 0.04 + h + 0.02), (0.40 * p.get("largeur", 1.0), 0.24 * p.get("largeur", 1.0), 0.02), 0.02)))
    return parts, k, (lo, hi)


def chaise_longue(p):
    return _siege_dim(p, 0.35, 0.6, 1.6, 0.55, couleur=TISSU)


def chaise_haute(p):
    parts, k, (lo, hi) = _siege_dim(p, 0.62, 0.35, 0.35, 0.35)
    parts.append(("plateau", BOIS, boite((0, 0.03, 0.72), (0.22, 0.20, 0.02), 0.01)))
    parts.append(("support", BOIS, boite((0, -0.10, 0.68), (0.22, 0.02, 0.04), 0.005)))
    return parts, k, (lo, hi)


def chaise_pliable(p):
    return _siege_dim(p, 0.45, 0.38, 0.38, 0.35, couleur=BOIS, pied_couleur=METAL)


def fauteuil_inclinable(p):
    return _siege_dim(p, 0.42, 0.75, 0.75, 0.55, accoudoirs=True, couleur=TISSU)


def canape_angle(p):
    lf = p.get("largeur", 1.0)
    parts = [("base", TISSU, boite((0, 0, 0.22), (0.90 * lf, 0.42, 0.13), 0.05)),
             ("base", TISSU, boite((0.48 * lf, 0.30, 0.22), (0.42, 0.60, 0.13), 0.05)),
             ("assise", TISSU, boite((-0.10 * lf, 0.05, 0.38), (0.62 * lf, 0.34, 0.07), 0.05)),
             ("assise", TISSU, boite((0.48 * lf, 0.42, 0.38), (0.34, 0.46, 0.07), 0.05)),
             ("dossier", TISSU, boite((0, -0.34, 0.52), (0.90 * lf, 0.095, 0.25), 0.06)),
             ("dossier", TISSU, boite((0.90 * lf - 0.04, 0.30, 0.52), (0.095, 0.60, 0.25), 0.06)),
             ("accoudoir", TISSU, boite((-0.80 * lf, 0, 0.40), (0.10, 0.42, 0.20), 0.06))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, cylindre((sx * 0.78 * lf, sy * 0.33, 0.045), 0.03, 0.045, 0.01)))
    return parts, 0.025, ((-0.90 * lf, -0.44, 0), (0.90 * lf, 0.90, 0.78))


def canape_2_places(p):
    return _canape_dim(p, 1.4)


def canape_3_places(p):
    return _canape_dim(p, 1.9)


def tabouret_bas(p):
    return _siege_dim(p, 0.30, 0.34, 0.34, 0.0, couleur=BOIS, pied_couleur=BOIS_FONCE)


def lit_double(p):
    return _lit_dim(p, 0.8)


def lit_superpose(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    w = 0.8 * lf
    parts = [("cadre", BOIS, boite((0, 0, 0.19), (w, 1.0, 0.06), 0.01)),
             ("matelas", BLANC, boite((0, 0.04, 0.34), (w - 0.03, 0.94, 0.08), 0.04)),
             ("cadre", BOIS, boite((0, 0, 1.09), (w, 1.0, 0.06), 0.01)),
             ("matelas", BLANC, boite((0, 0.04, 1.24), (w - 0.03, 0.94, 0.08), 0.04))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("montant", BOIS_FONCE, boite((sx * w, sy, 0.95 * hf), (0.04, 0.04, 0.95 * hf), 0.008)))
    parts.append(("échelle", BOIS_FONCE, boite((-w + 0.05, 0.95, 0.55), (0.02, 0.03, 0.55), 0.006)))
    return parts, 0.015, ((-w - 0.04, -1.04, 0), (w + 0.04, 1.04, 1.9 * hf))


def berceau(p):
    parts = [("panier", BOIS, boite((0, 0, 0.42), (0.34, 0.55, 0.14), 0.04)),
             ("matelas", BLANC, boite((0, 0.02, 0.58), (0.30, 0.50, 0.04), 0.03))]
    for sx in (-1, 1):
        parts.append(("patin", BOIS_FONCE, capsule((sx * 0.24, 0, 0.045), 0.04, 0.45, axe="y")))
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, cylindre((sx * 0.24, sy * 0.42, 0.16), 0.025, 0.14, 0.008)))
    return parts, 0.02, ((-0.34, -0.55, 0), (0.34, 0.55, 0.62))


def matelas(p):
    return [("matelas", BLANC, boite((0, 0, 0.12), (0.8, 1.0, 0.12), 0.06)),
            ("oreiller", TISSU, boite((0, -0.72, 0.20), (0.35, 0.16, 0.06), 0.05))], 0.03, \
        ((-0.8, -1.0, 0), (0.8, 1.0, 0.28))


def paravent(p):
    parts = [("panneau", BOIS, boite((x, 0, 0.90), (0.26, 0.02, 0.90), 0.01)) for x in (-0.50, 0.0, 0.50)]
    return parts, 0.0, ((-0.76, -0.02, 0), (0.76, 0.02, 1.80))


def portemanteau(p):
    h = 1.70 * p.get("hauteur", 1.0)
    parts = [("base", NOIR, cylindre((0, 0, 0.02), 0.20, 0.02, 0.008)),
             ("tige", METAL, cylindre((0, 0, h / 2), 0.018, h / 2)),
             ("sommet", NOIR, sphere((0, 0, h), 0.035))]
    for axe in ("x", "y"):
        for s in (-1, 1):
            parts.append(("crochet", METAL, capsule((s * 0.07, 0, h - 0.20), 0.012, 0.07, axe=axe)))
    return parts, 0.010, ((-0.22, -0.22, 0), (0.22, 0.22, h + 0.04))


def assiette(p):
    return _contenant_dim([(0, 0.10), (0.004, 0.125), (0.018, 0.13)], BLANC, mur=0.006, fond=0.008)


def assiette_creuse(p):
    return _contenant_dim([(0, 0.055), (0.02, 0.095), (0.06, 0.13)], BLANC, mur=0.010, fond=0.022)


def soucoupe(p):
    return _contenant_dim([(0, 0.075), (0.008, 0.09), (0.018, 0.095)], BLANC, mur=0.005, fond=0.007)


def plateau(p):
    w, d = 0.50 * p.get("largeur", 1.0), 0.35 * p.get("largeur", 1.0)
    parts = [("fond", BOIS, boite((0, 0, 0.015), (w / 2, d / 2, 0.015), 0.008))]
    for s in (-1, 1):
        parts.append(("bord", BOIS, boite((s * (w / 2 - 0.015), 0, 0.040), (0.015, d / 2, 0.025), 0.005)))
        parts.append(("bord", BOIS, boite((0, s * (d / 2 - 0.015), 0.040), (w / 2 - 0.03, 0.015, 0.025), 0.005)))
    return parts, 0.0, ((-w / 2, -d / 2, 0), (w / 2, d / 2, 0.065))


def carafe(p):
    parts = [("carafe", (0.78, 0.88, 0.95), revolution((0, 0, 0), [(0, 0.050), (0.03, 0.090), (0.14, 0.075), (0.20, 0.035), (0.24, 0.030)], mur=0.012, fond=0.022))]
    parts.append(("anse", (0.78, 0.88, 0.95), tore((0.075, 0, 0.150), 0.050, 0.008, axe="y")))
    return parts, 0.006, ((-0.09, -0.09, 0), (0.13, 0.09, 0.24))


def pichet(p):
    parts = [("pichet", BLANC, revolution((0, 0, 0), [(0, 0.060), (0.03, 0.100), (0.10, 0.110), (0.16, 0.060), (0.18, 0.055)], mur=0.012, fond=0.022))]
    parts.append(("anse", BLANC, tore((0.100, 0, 0.100), 0.050, 0.010, axe="y")))
    parts.append(("bec", BLANC, capsule((0.085, 0, 0.165), 0.020, 0.030, axe="x")))
    return parts, 0.006, ((-0.11, -0.11, 0), (0.15, 0.11, 0.18))


def theiere(p):
    parts = [("théière", BLANC, revolution((0, 0, 0), [(0, 0.080), (0.02, 0.100), (0.06, 0.130), (0.12, 0.120), (0.14, 0.060)], mur=0.006, fond=0.010))]
    parts.append(("bec", BLANC, capsule((0.120, 0, 0.100), 0.020, 0.050, axe="x")))
    parts.append(("anse", BLANC, tore((-0.110, 0, 0.090), 0.050, 0.008, axe="y")))
    parts.append(("couvercle", BLANC, cylindre((0, 0, 0.132), 0.065, 0.012, 0.005)))
    parts.append(("bouton", METAL, sphere((0, 0, 0.150), 0.015)))
    return parts, 0.006, ((-0.16, -0.13, 0), (0.17, 0.13, 0.17))


def cafetiere(p):
    parts = [("corps", METAL, cylindre((0, 0, 0.11), 0.09, 0.11, 0.010)),
             ("couvercle", NOIR, cylindre((0, 0, 0.225), 0.07, 0.015, 0.005)),
             ("bec", METAL, capsule((0.10, 0, 0.20), 0.018, 0.045, axe="x")),
             ("anse", NOIR, tore((-0.10, 0, 0.12), 0.055, 0.009, axe="y"))]
    return parts, 0.008, ((-0.16, -0.09, 0), (0.15, 0.09, 0.24))


def poele(p):
    parts = [("poêle", NOIR, revolution((0, 0, 0), [(0, 0.100), (0.01, 0.130), (0.03, 0.135)], mur=0.006, fond=0.012)),
             ("manche", NOIR, capsule((0.20, 0, 0.030), 0.015, 0.090, axe="x"))]
    return parts, 0.006, ((-0.135, -0.135, 0), (0.30, 0.135, 0.06))


def faitout(p):
    parts = [("faitout", METAL, revolution((0, 0, 0), [(0, 0.100), (0.02, 0.120), (0.14, 0.120)], mur=0.007, fond=0.015))]
    for s in (-1, 1):
        parts.append(("poignée", NOIR, capsule((s * 0.13, 0, 0.11), 0.012, 0.05, axe="x")))
    return parts, 0.006, ((-0.19, -0.12, 0), (0.19, 0.12, 0.14))


def saladier(p):
    return _contenant_dim([(0, 0.050), (0.02, 0.090), (0.10, 0.140), (0.14, 0.150)], BLANC, mur=0.007, fond=0.012)


def passoire(p):
    parts = [("passoire", BLANC, revolution((0, 0, 0), [(0, 0.050), (0.02, 0.090), (0.10, 0.140), (0.14, 0.150)]))]
    for s in (-1, 1):
        parts.append(("poignée", METAL, capsule((s * 0.16, 0, 0.10), 0.016, 0.050, axe="x")))
    return parts, 0.008, ((-0.22, -0.15, 0), (0.22, 0.15, 0.14))


def planche_a_decouper(p):
    return [("planche", BOIS, boite((0, 0, 0.020), (0.30 * p.get("largeur", 1.0), 0.20, 0.020), 0.012)),
            ("poignée", BOIS, boite((0.35 * p.get("largeur", 1.0), 0, 0.020), (0.06, 0.06, 0.020), 0.010))], 0.008, \
        ((-0.30, -0.20, 0), (0.41 * p.get("largeur", 1.0), 0.20, 0.04))


def rouleau_a_patisserie(p):
    lf = p.get("largeur", 1.0)
    parts = [("rouleau", BOIS, cylindre((0, 0, 0.040), 0.040, 0.18 * lf, 0.010, axe="x"))]
    for s in (-1, 1):
        parts.append(("poignée", BOIS_FONCE, cylindre((s * 0.20 * lf, 0, 0.040), 0.015, 0.04, 0.006, axe="x")))
    return parts, 0.008, ((-0.24 * lf, -0.04, 0), (0.24 * lf, 0.04, 0.08))


def couteau(p):
    return [("lame", METAL, boite((0.10, 0, 0.015), (0.15, 0.025, 0.015), 0.004)),
            ("manche", NOIR, boite((-0.10, 0, 0.020), (0.08, 0.020, 0.020), 0.008))], 0.006, \
        ((-0.18, -0.025, 0), (0.25, 0.025, 0.04))


def fourchette(p):
    parts = [("manche", METAL, boite((0, 0, 0.015), (0.09, 0.015, 0.015), 0.005)),
             ("tête", METAL, boite((0.12, 0, 0.015), (0.04, 0.030, 0.010), 0.004))]
    for y in (-0.020, 0.0, 0.020):
        parts.append(("dent", METAL, boite((0.19, y, 0.015), (0.05, 0.006, 0.009), 0.003)))
    return parts, 0.004, ((-0.09, -0.030, 0), (0.24, 0.030, 0.03))


def cuillere(p):
    return [("manche", METAL, boite((0, 0, 0.015), (0.09, 0.015, 0.012), 0.005)),
            ("cuillère", METAL, sphere((0.125, 0, 0.035), 0.040))], 0.006, \
        ((-0.09, -0.040, 0), (0.165, 0.040, 0.075))


def spatule(p):
    return [("manche", NOIR, boite((0, 0, 0.015), (0.09, 0.015, 0.012), 0.005)),
            ("tête", NOIR, boite((0.14, 0, 0.015), (0.06, 0.050, 0.010), 0.004))], 0.004, \
        ((-0.09, -0.050, 0), (0.20, 0.050, 0.03))


def louche(p):
    parts = [("manche", METAL, capsule((0.15, 0, 0.050), 0.015, 0.15, axe="x")),
             ("louche", METAL, sphere((0.32, 0, 0.045), 0.050))]
    return parts, 0.006, ((0.0, -0.05, 0), (0.37, 0.05, 0.10))


def verre_a_pied(p):
    parts = [("pied", (0.78, 0.88, 0.95), cylindre((0, 0, 0.005), 0.045, 0.005, 0.003)),
             ("tige", (0.78, 0.88, 0.95), cylindre((0, 0, 0.060), 0.008, 0.060)),
             ("coupe", (0.78, 0.88, 0.95), revolution((0, 0, 0.110), [(0, 0.040), (0.02, 0.055), (0.10, 0.060)], mur=0.004, fond=0.006))]
    return parts, 0.005, ((-0.06, -0.06, 0), (0.06, 0.06, 0.21))


def flute(p):
    parts = [("pied", (0.78, 0.88, 0.95), cylindre((0, 0, 0.005), 0.040, 0.005, 0.003)),
             ("tige", (0.78, 0.88, 0.95), cylindre((0, 0, 0.075), 0.010, 0.075)),
             ("coupe", (0.78, 0.88, 0.95), revolution((0, 0, 0.140), [(0, 0.030), (0.02, 0.036), (0.15, 0.040)], mur=0.007, fond=0.012))]
    return parts, 0.005, ((-0.045, -0.045, 0), (0.045, 0.045, 0.29))


def chope(p):
    parts = [("chope", (0.78, 0.88, 0.95), revolution((0, 0, 0), [(0, 0.050), (0.02, 0.065), (0.12, 0.065)])),
             ("anse", (0.78, 0.88, 0.95), tore((0.070, 0, 0.070), 0.035, 0.010, axe="y"))]
    return parts, 0.006, ((-0.065, -0.065, 0), (0.115, 0.065, 0.12))


def bocal(p):
    parts = [("bocal", (0.78, 0.88, 0.95), revolution((0, 0, 0), [(0, 0.070), (0.02, 0.085), (0.12, 0.085), (0.13, 0.060)])),
             ("couvercle", METAL, cylindre((0, 0, 0.132), 0.072, 0.012, 0.005))]
    return parts, 0.006, ((-0.085, -0.085, 0), (0.085, 0.085, 0.144))


def pot_confiture(p):
    parts = [("pot", (0.78, 0.88, 0.95), revolution((0, 0, 0), [(0, 0.045), (0.015, 0.055), (0.08, 0.055)])),
             ("couvercle", ORANGE, cylindre((0, 0, 0.080), 0.052, 0.010, 0.004)),
             ("étiquette", BLANC, boite((0, 0.058, 0.045), (0.030, 0.004, 0.030), 0.004))]
    return parts, 0.005, ((-0.055, -0.055, 0), (0.055, 0.062, 0.09))


def boite_conserves(p):
    parts = [("boîte", METAL, cylindre((0, 0, 0.070), 0.060, 0.070, 0.006)),
             ("fond", METAL, cylindre((0, 0, 0.008), 0.062, 0.008, 0.004)),
             ("couvercle", METAL, cylindre((0, 0, 0.140), 0.062, 0.008, 0.004))]
    return parts, 0.005, ((-0.062, -0.062, 0), (0.062, 0.062, 0.148))


def thermos(p):
    parts = [("corps", METAL, cylindre((0, 0, 0.11), 0.055, 0.11, 0.008)),
             ("bouchon", NOIR, cylindre((0, 0, 0.235), 0.050, 0.025, 0.006)),
             ("poignée", NOIR, capsule((0.060, 0, 0.12), 0.014, 0.06))]
    return parts, 0.006, ((-0.055, -0.055, 0), (0.08, 0.055, 0.26))


def bouilloire(p):
    parts = [("bouilloire", METAL, revolution((0, 0, 0), [(0, 0.080), (0.02, 0.100), (0.10, 0.100), (0.14, 0.050)])),
             ("bec", METAL, capsule((0.130, 0, 0.110), 0.020, 0.050, axe="x")),
             ("anse", NOIR, tore((-0.100, 0, 0.100), 0.060, 0.009, axe="y")),
             ("couvercle", NOIR, cylindre((0, 0, 0.140), 0.045, 0.010, 0.004))]
    return parts, 0.006, ((-0.16, -0.11, 0), (0.18, 0.11, 0.16))


def grille_pain(p):
    parts = [("corps", METAL, boite((0, 0, 0.080), (0.15 * p.get("largeur", 1.0), 0.10, 0.080), 0.015)),
             ("fente", NOIR, boite((0, 0, 0.162), (0.13, 0.012, 0.006), 0.003)),
             ("fente", NOIR, boite((0, 0.035, 0.162), (0.13, 0.012, 0.006), 0.003)),
             ("levier", NOIR, boite((0.15 * p.get("largeur", 1.0) + 0.002, 0, 0.10), (0.012, 0.020, 0.030), 0.004))]
    return parts, 0.010, ((-0.15, -0.10, 0), (0.17, 0.10, 0.17))


def balance_cuisine(p):
    parts = [("base", METAL, boite((0, 0, 0.020), (0.12, 0.12, 0.020), 0.008)),
             ("plateau", METAL, cylindre((0, 0, 0.055), 0.10, 0.010, 0.005)),
             ("écran", NOIR, boite((0, -0.10, 0.06), (0.05, 0.012, 0.030), 0.005))]
    return parts, 0.008, ((-0.12, -0.12, 0), (0.12, 0.12, 0.065))


def mixeur(p):
    parts = [("base", METAL, boite((0, 0, 0.030), (0.10, 0.10, 0.030), 0.010)),
             ("colonne", METAL, boite((-0.08, 0, 0.20), (0.03, 0.03, 0.17), 0.008)),
             ("tête", METAL, boite((0, 0, 0.37), (0.12, 0.05, 0.04), 0.015)),
             ("bol", (0.78, 0.88, 0.95), cylindre((0.04, 0, 0.12), 0.060, 0.12, 0.010))]
    return parts, 0.012, ((-0.11, -0.10, 0), (0.12, 0.10, 0.41))


def egouttoir(p):
    parts = [("plateau", METAL, boite((0, 0, 0.015), (0.20, 0.12, 0.015), 0.008))]
    for x in (-0.10, 0.0, 0.10):
        parts.append(("séparateur", METAL, boite((x, 0, 0.110), (0.008, 0.10, 0.080), 0.004)))
    return parts, 0.006, ((-0.20, -0.12, 0), (0.20, 0.12, 0.19))


def seau(p):
    parts = [("seau", METAL, revolution((0, 0, 0), [(0, 0.090), (0.02, 0.110), (0.20, 0.130)], mur=0.008, fond=0.015)),
             ("anse", METAL, tore((0, 0, 0.210), 0.140, 0.010, axe="y"))]
    return parts, 0.006, ((-0.14, -0.14, 0), (0.14, 0.14, 0.36))


def arrosoir(p):
    parts = [("corps", VERT, revolution((0, 0, 0), [(0, 0.080), (0.02, 0.100), (0.12, 0.100)], mur=0.007, fond=0.012)),
             ("bec", VERT, capsule((0.160, 0, 0.120), 0.018, 0.080, axe="x")),
             ("anse", NOIR, tore((-0.080, 0, 0.150), 0.050, 0.008, axe="y")),
             ("poignée", NOIR, capsule((0, 0, 0.200), 0.012, 0.070, axe="x"))]
    return parts, 0.006, ((-0.13, -0.10, 0), (0.24, 0.10, 0.22))


def entonnoir(p):
    return _contenant_dim([(0, 0.012), (0.02, 0.020), (0.14, 0.090)], VERT, mur=0.004, fond=0.008)


def ordinateur_portable(p):
    lf = p.get("largeur", 1.0)
    parts = [("base", METAL, boite((0, 0, 0.020), (0.17 * lf, 0.12, 0.020), 0.010)),
             ("écran", NOIR, boite((0, -0.11, 0.170), (0.17 * lf, 0.012, 0.14), 0.012)),
             ("dalle", (0.06, 0.08, 0.14), boite((0, -0.095, 0.170), (0.15 * lf, 0.006, 0.12), 0.004)),
             ("clavier", NOIR, boite((0, 0.02, 0.041), (0.15 * lf, 0.06, 0.004), 0.002))]
    return parts, 0.008, ((-0.17 * lf, -0.12, 0), (0.17 * lf, 0.12, 0.31))


def clavier(p):
    lf = p.get("largeur", 1.0)
    parts = [("base", NOIR, boite((0, 0, 0.015), (0.22 * lf, 0.07, 0.015), 0.008))]
    for iy, y in enumerate((-0.040, 0.0, 0.040)):
        for ix in range(10):
            x = -0.180 + 0.040 * ix
            parts.append(("touche", BLANC, boite((x, y, 0.034), (0.016, 0.014, 0.008), 0.004)))
    return parts, 0.004, ((-0.22 * lf, -0.07, 0), (0.22 * lf, 0.07, 0.042))


def souris(p):
    parts = [("souris", NOIR, boite((0, 0, 0.030), (0.050, 0.080, 0.030), 0.025)),
             ("câble", NOIR, capsule((0, -0.130, 0.012), 0.008, 0.060, axe="y"))]
    return parts, 0.008, ((-0.05, -0.19, 0), (0.05, 0.08, 0.06))


def imprimante(p):
    parts = [("corps", BLANC, boite((0, 0, 0.100), (0.22, 0.16, 0.100), 0.018)),
             ("bac", BLANC, boite((0, 0.170, 0.050), (0.18, 0.060, 0.020), 0.008)),
             ("feuille", BLANC, boite((0, 0, 0.205), (0.16, 0.110, 0.006), 0.003)),
             ("pupitre", NOIR, boite((0, 0.110, 0.195), (0.08, 0.030, 0.020), 0.006))]
    return parts, 0.010, ((-0.22, -0.16, 0), (0.22, 0.23, 0.211))


def enceinte(p):
    parts = [("caisson", NOIR, boite((0, 0, 0.250), (0.12, 0.10, 0.250), 0.015)),
             ("grave", METAL, cylindre((0, 0.100, 0.140), 0.055, 0.012, 0.006, axe="y")),
             ("aigu", METAL, cylindre((0, 0.100, 0.350), 0.030, 0.010, 0.005, axe="y"))]
    return parts, 0.010, ((-0.12, -0.10, 0), (0.12, 0.112, 0.50))


def casque(p):
    parts = [("arceau", NOIR, tore((0, 0, 0.160), 0.100, 0.012, axe="y"))]
    for s in (-1, 1):
        parts.append(("oreillette", NOIR, cylindre((s * 0.100, 0, 0.050), 0.050, 0.020, 0.010, axe="x")))
    return parts, 0.008, ((-0.12, -0.05, 0), (0.12, 0.05, 0.272))


def micro(p):
    parts = [("pied", NOIR, cylindre((0, 0, 0.015), 0.100, 0.015, 0.008)),
             ("tige", METAL, capsule((0, 0, 0.250), 0.010, 0.230)),
             ("micro", NOIR, capsule((0, 0, 0.530), 0.040, 0.060)),
             ("araignée", METAL, tore((0, 0, 0.530), 0.050, 0.008, axe="y"))]
    return parts, 0.008, ((-0.10, -0.10, 0), (0.10, 0.10, 0.59))


def webcam(p):
    parts = [("socle", NOIR, boite((0, 0, 0.010), (0.10, 0.06, 0.010), 0.005)),
             ("tige", METAL, capsule((0, 0, 0.080), 0.012, 0.060)),
             ("tête", NOIR, boite((0, 0, 0.160), (0.06, 0.03, 0.035), 0.012)),
             ("objectif", METAL, cylindre((0, 0.030, 0.160), 0.025, 0.010, 0.005, axe="y"))]
    return parts, 0.008, ((-0.10, -0.06, 0), (0.10, 0.04, 0.195))


def appareil_photo(p):
    parts = [("boîtier", NOIR, boite((0, 0, 0.070), (0.09, 0.05, 0.070), 0.012)),
             ("objectif", NOIR, cylindre((0, 0.060, 0.070), 0.045, 0.035, 0.008, axe="y")),
             ("flash", BLANC, boite((0, 0.040, 0.140), (0.05, 0.010, 0.012), 0.004)),
             ("déclencheur", METAL, cylindre((-0.06, 0, 0.145), 0.012, 0.008)) ]
    return parts, 0.008, ((-0.09, -0.05, 0), (0.09, 0.095, 0.155))


def camera(p):
    parts = [("corps", NOIR, boite((0, 0, 0.120), (0.14, 0.07, 0.120), 0.015)),
             ("objectif", NOIR, cylindre((0.02, 0.080, 0.120), 0.040, 0.040, 0.008, axe="y")),
             ("poignée", NOIR, boite((0, 0, 0.260), (0.08, 0.04, 0.030), 0.010)),
             ("viseur", NOIR, boite((-0.10, -0.08, 0.160), (0.03, 0.02, 0.040), 0.008))]
    return parts, 0.010, ((-0.14, -0.10, 0), (0.14, 0.12, 0.29))


def telephone(p):
    parts = [("boîtier", NOIR, boite((0, 0, 0.008), (0.045, 0.090, 0.008), 0.007)),
             ("écran", (0.06, 0.08, 0.14), boite((0, 0, 0.017), (0.038, 0.075, 0.003), 0.002)),
             ("caméra", METAL, sphere((0, -0.080, 0.018), 0.006))]
    return parts, 0.004, ((-0.045, -0.09, 0), (0.045, 0.09, 0.020))


def tablette(p):
    parts = [("boîtier", NOIR, boite((0, 0, 0.008), (0.13, 0.19, 0.008), 0.007)),
             ("écran", (0.06, 0.08, 0.14), boite((0, 0, 0.017), (0.115, 0.175, 0.003), 0.002))]
    return parts, 0.004, ((-0.13, -0.19, 0), (0.13, 0.19, 0.020))


def television(p):
    return _ecran_dim(p, 0.90, 0.55, nom="télévision")


def radio(p):
    parts = [("corps", BOIS_FONCE, boite((0, 0, 0.100), (0.20, 0.070, 0.100), 0.015)),
             ("haut-parleur", NOIR, cylindre((-0.06, 0.070, 0.100), 0.060, 0.010, 0.005, axe="y")),
             ("aigu", METAL, cylindre((0.10, 0.070, 0.100), 0.035, 0.008, 0.004, axe="y")),
             ("antenne", METAL, capsule((0.15, 0, 0.250), 0.006, 0.120))]
    return parts, 0.008, ((-0.20, -0.07, 0), (0.20, 0.08, 0.37))


def projecteur(p):
    parts = [("socle", NOIR, boite((0, 0, 0.015), (0.12, 0.12, 0.015), 0.008)),
             ("tige", METAL, capsule((0, 0, 0.160), 0.015, 0.130)),
             ("tête", NOIR, boite((0, 0, 0.310), (0.10, 0.07, 0.070), 0.015)),
             ("objectif", METAL, cylindre((0, 0.070, 0.310), 0.040, 0.010, 0.005, axe="y"))]
    return parts, 0.010, ((-0.12, -0.12, 0), (0.12, 0.08, 0.38))


def lampe_bureau(p):
    parts = [("socle", NOIR, cylindre((0, 0, 0.015), 0.100, 0.015, 0.006)),
             ("bras", METAL, capsule((0, 0, 0.250), 0.012, 0.230)),
             ("bras", METAL, capsule((0.100, 0, 0.480), 0.012, 0.100, axe="x")),
             ("abat-jour", ORANGE, revolution((0.200, 0, 0.450), [(0, 0.050), (0.080, 0.090)])),
             ("ampoule", BLANC, sphere((0.200, 0, 0.440), 0.035))]
    return parts, 0.010, ((-0.10, -0.10, 0), (0.29, 0.10, 0.53))


def lampion(p):
    parts = [("socle", NOIR, cylindre((0, 0, 0.010), 0.100, 0.010, 0.005)),
             ("corps", ORANGE, cylindre((0, 0, 0.140), 0.090, 0.130, 0.015)),
             ("couvercle", NOIR, cylindre((0, 0, 0.275), 0.070, 0.020, 0.008)),
             ("anse", METAL, tore((0, 0, 0.310), 0.050, 0.008, axe="y"))]
    return parts, 0.010, ((-0.10, -0.10, 0), (0.10, 0.10, 0.368))


def ventilateur(p):
    parts = [("socle", NOIR, cylindre((0, 0, 0.015), 0.120, 0.015, 0.008)),
             ("tige", METAL, capsule((0, 0, 0.300), 0.012, 0.280)),
             ("moyeu", NOIR, sphere((0, 0, 0.620), 0.060))]
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        parts.append(("pale", BLANC, boite((sx * 0.100, 0, 0.620 + sy * 0.100), (0.090 if sx else 0.025, 0.015, 0.025 if sx else 0.090), 0.010)))
    parts.append(("grille", METAL, tore((0, 0.0, 0.620), 0.180, 0.008, axe="y")))
    return parts, 0.010, ((-0.18, -0.12, 0), (0.18, 0.12, 0.81))


def climatiseur(p):
    parts = [("corps", BLANC, boite((0, 0, 0.600), (0.25, 0.120, 0.600), 0.020))]
    for i in range(4):
        parts.append(("ailette", NOIR, boite((0, 0.120, 0.900 + 0.045 * i), (0.20, 0.010, 0.012), 0.004)))
    parts.append(("écran", NOIR, boite((0, 0.120, 0.750), (0.06, 0.010, 0.025), 0.005)))
    return parts, 0.012, ((-0.25, -0.12, 0), (0.25, 0.13, 1.20))


def chargeur(p):
    parts = [("boîtier", NOIR, boite((0, 0, 0.030), (0.060, 0.060, 0.030), 0.010)),
             ("câble", NOIR, capsule((0.150, 0, 0.015), 0.008, 0.090, axe="x")),
             ("prise", BLANC, boite((0.270, 0, 0.015), (0.030, 0.020, 0.015), 0.006))]
    return parts, 0.006, ((-0.06, -0.06, 0), (0.30, 0.06, 0.06))


def multiprise(p):
    parts = [("corps", BLANC, boite((0, 0, 0.020), (0.30, 0.06, 0.020), 0.008))]
    for x in (-0.21, -0.07, 0.07, 0.21):
        parts.append(("prise", NOIR, boite((x, 0, 0.040), (0.045, 0.035, 0.006), 0.004)))
    parts.append(("câble", NOIR, capsule((-0.380, 0, 0.010), 0.008, 0.080, axe="x")))
    return parts, 0.006, ((-0.46, -0.06, 0), (0.30, 0.06, 0.05))


def marteau(p):
    parts = [("manche", BOIS, capsule((0, 0, 0.200), 0.015, 0.200)),
             ("tête", METAL, boite((0, 0, 0.400), (0.120, 0.030, 0.030), 0.010)),
             ("panne", METAL, boite((0.150, 0, 0.400), (0.040, 0.020, 0.020), 0.008))]
    return parts, 0.008, ((-0.02, -0.03, 0), (0.19, 0.03, 0.43))


def tournevis(p):
    parts = [("manche", ORANGE, capsule((0, 0, 0.080), 0.025, 0.080)),
             ("tige", METAL, cylindre((0, 0, 0.300), 0.008, 0.150)),
             ("pointe", METAL, boite((0, 0, 0.470), (0.006, 0.006, 0.020), 0.002))]
    return parts, 0.005, ((-0.025, -0.025, 0), (0.025, 0.025, 0.49))


def cle_molette(p):
    parts = [("manche", METAL, boite((0, 0, 0.020), (0.120, 0.030, 0.020), 0.008)),
             ("tête", METAL, boite((0.160, 0, 0.020), (0.060, 0.040, 0.020), 0.008)),
             ("mâchoire", METAL, boite((0.220, 0.030, 0.020), (0.030, 0.012, 0.020), 0.005)),
             ("mâchoire", METAL, boite((0.220, -0.030, 0.020), (0.030, 0.012, 0.020), 0.005)),
             ("vis", METAL, cylindre((0.180, 0, 0.020), 0.014, 0.020, 0.004, axe="x"))]
    return parts, 0.005, ((-0.12, -0.04, 0), (0.25, 0.04, 0.04))


def pince(p):
    parts = [("pivot", METAL, cylindre((0, 0, 0.300), 0.025, 0.030, 0.005, axe="y"))]
    for s in (-1, 1):
        parts.append(("manche", METAL, boite((s * 0.030, 0, 0.150), (0.018, 0.010, 0.150), 0.005)))
        parts.append(("mâchoire", METAL, boite((s * 0.020, 0, 0.360), (0.018, 0.014, 0.040), 0.005)))
    return parts, 0.006, ((-0.05, -0.03, 0), (0.05, 0.03, 0.40))


def scie(p):
    parts = [("lame", METAL, boite((0.100, 0, 0.015), (0.220, 0.050, 0.015), 0.004)),
             ("poignée", BOIS_FONCE, boite((-0.180, 0, 0.030), (0.070, 0.030, 0.030), 0.010))]
    return parts, 0.006, ((-0.25, -0.05, 0), (0.32, 0.05, 0.06))


def perceuse(p):
    parts = [("corps", ORANGE, boite((0.020, 0, 0.070), (0.140, 0.050, 0.070), 0.015)),
             ("poignée", NOIR, boite((-0.120, 0, 0.120), (0.030, 0.040, 0.120), 0.010)),
             ("mandrin", METAL, cylindre((0.190, 0, 0.070), 0.040, 0.030, 0.008, axe="x")),
             ("foret", METAL, capsule((0.300, 0, 0.070), 0.008, 0.080, axe="x"))]
    return parts, 0.008, ((-0.15, -0.05, 0), (0.38, 0.05, 0.24))


def niveau(p):
    parts = [("règle", METAL, boite((0, 0, 0.030), (0.250, 0.030, 0.030), 0.008)),
             ("fiole", (0.22, 0.55, 0.35), cylindre((0, 0, 0.068), 0.012, 0.080, 0.004, axe="x"))]
    return parts, 0.005, ((-0.25, -0.03, 0), (0.25, 0.03, 0.08))


def metre_ruban(p):
    parts = [("boîtier", (0.95, 0.75, 0.15), boite((0, 0, 0.040), (0.060, 0.060, 0.040), 0.010)),
             ("ruban", BLANC, capsule((0.150, 0, 0.030), 0.012, 0.090, axe="x")),
             ("clip", METAL, boite((0, -0.060, 0.050), (0.020, 0.010, 0.020), 0.004))]
    return parts, 0.006, ((-0.07, -0.07, 0), (0.25, 0.07, 0.08))


def echelle(p):
    h = 1.80 * p.get("hauteur", 1.0)
    parts = [("montant", BOIS, boite((s * 0.220, 0, h / 2), (0.025, 0.030, h / 2), 0.006)) for s in (-1, 1)]
    for z in np.linspace(0.20, h - 0.10, 6):
        parts.append(("barreau", BOIS, boite((0, 0, z), (0.220, 0.020, 0.020), 0.005)))
    return parts, 0.0, ((-0.245, -0.03, 0), (0.245, 0.03, h))


def escabeau(p):
    parts = []
    for i, z in enumerate((0.16, 0.36, 0.56)):
        parts.append(("marche", BOIS, boite((-0.10 * i, 0, z), (0.250, 0.150, 0.020), 0.008)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, boite((sx * 0.220, sy * 0.120, 0.280), (0.025, 0.025, 0.280), 0.006)))
    parts.append(("renfort", BOIS_FONCE, boite((-0.10, 0, 0.300), (0.220, 0.130, 0.020), 0.005)))
    return parts, 0.008, ((-0.35, -0.15, 0), (0.30, 0.15, 0.58))


def caisse_a_outils(p):
    parts = [("caisse", METAL, boite((0, 0, 0.100), (0.250, 0.120, 0.100), 0.012)),
             ("couvercle", METAL, boite((0, 0, 0.210), (0.260, 0.130, 0.020), 0.008)),
             ("poignée", NOIR, tore((0, 0, 0.260), 0.080, 0.012, axe="y")),
             ("loquet", METAL, boite((0, 0.130, 0.160), (0.030, 0.012, 0.030), 0.005))]
    return parts, 0.008, ((-0.26, -0.13, 0), (0.26, 0.142, 0.352))


def etau(p):
    parts = [("socle", METAL, boite((0, 0, 0.020), (0.120, 0.100, 0.020), 0.008)),
             ("mâchoire", METAL, boite((-0.060, 0, 0.100), (0.030, 0.100, 0.080), 0.008)),
             ("mâchoire", METAL, boite((0.060, 0, 0.100), (0.030, 0.100, 0.080), 0.008)),
             ("vis", METAL, cylindre((0.150, 0, 0.100), 0.015, 0.080, 0.004, axe="x")),
             ("poignée", METAL, capsule((0.230, 0, 0.100), 0.008, 0.050, axe="y"))]
    return parts, 0.006, ((-0.12, -0.10, 0), (0.28, 0.10, 0.18))


def rouleau_peinture(p):
    parts = [("manche", BOIS, capsule((0, 0, 0.150), 0.012, 0.150)),
             ("bras", METAL, capsule((0.090, 0, 0.300), 0.012, 0.090, axe="x")),
             ("rouleau", BLANC, cylindre((0.200, 0, 0.300), 0.050, 0.100, 0.010, axe="y"))]
    return parts, 0.008, ((-0.02, -0.10, 0), (0.30, 0.10, 0.36))


def pinceau(p):
    parts = [("manche", BOIS, capsule((0, 0, 0.150), 0.015, 0.150)),
             ("vire", METAL, cylindre((0, 0, 0.330), 0.018, 0.030, 0.004)),
             ("soies", NOIR, boite((0, 0, 0.385), (0.020, 0.020, 0.035), 0.008))]
    return parts, 0.005, ((-0.02, -0.02, 0), (0.02, 0.02, 0.42))


def brouette(p):
    parts = [("bac", METAL, boite((0, 0, 0.180), (0.300, 0.220, 0.100), 0.030)),
             ("roue", NOIR, cylindre((0, 0, 0.120), 0.120, 0.040, 0.010, axe="y")),
             ("poignée", BOIS, capsule((-0.420, 0, 0.220), 0.015, 0.120, axe="x"))]
    for sy in (-1, 1):
        parts.append(("pied", METAL, boite((-0.250, sy * 0.150, 0.060), (0.020, 0.020, 0.060), 0.005)))
    return parts, 0.010, ((-0.54, -0.22, 0), (0.30, 0.22, 0.28))


def pot_de_fleur(p):
    parts = [("pot", TERRE, revolution((0, 0, 0), [(0, 0.080), (0.02, 0.090), (0.16, 0.110)])),
             ("tige", VERT, capsule((0, 0, 0.280), 0.012, 0.180)),
             ("fleur", ORANGE, sphere((0, 0, 0.480), 0.060)),
             ("feuille", VERT, sphere((0.045, 0, 0.300), 0.050))]
    return parts, 0.010, ((-0.11, -0.11, 0), (0.11, 0.11, 0.54))


def jardiniere(p):
    lf = p.get("largeur", 1.0)
    parts = [("bac", TERRE, boite((0, 0, 0.120), (0.450 * lf, 0.150, 0.120), 0.020)),
             ("terre", BOIS_FONCE, boite((0, 0, 0.230), (0.420 * lf, 0.130, 0.020), 0.008))]
    for x in (-0.300, 0.0, 0.300):
        parts.append(("tige", VERT, capsule((x * lf, 0, 0.340), 0.010, 0.100)))
        parts.append(("fleur", ORANGE, sphere((x * lf, 0, 0.460), 0.050)))
    return parts, 0.010, ((-0.45 * lf, -0.15, 0), (0.45 * lf, 0.15, 0.51))


def arbre(p):
    parts = [("tronc", BOIS_FONCE, cylindre((0, 0, 0.600), 0.070, 0.600, 0.010)),
             ("feuillage", VERT, sphere((0, 0, 1.250), 0.320)),
             ("feuillage", VERT, sphere((0.180, 0, 1.450), 0.250)),
             ("feuillage", VERT, sphere((-0.180, 0, 1.430), 0.240))]
    return parts, 0.020, ((-0.32, -0.32, 0), (0.32, 0.32, 1.70))


def buisson(p):
    parts = [("feuillage", VERT, sphere((0, 0, 0.180), 0.180)),
             ("feuillage", VERT, sphere((0.160, 0, 0.240), 0.160)),
             ("feuillage", VERT, sphere((-0.160, 0, 0.230), 0.155)),
             ("feuillage", VERT, sphere((0, 0.160, 0.250), 0.150))]
    return parts, 0.020, ((-0.32, -0.32, 0), (0.32, 0.32, 0.41))


def balancelle(p):
    parts, k, (lo, hi) = _siege_dim(p, 0.45, 1.4, 0.6, 0.45, accoudoirs=True, couleur=BOIS)
    h = 1.80
    lf = p.get("largeur", 1.0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("montant", BOIS_FONCE, boite((sx * 0.64 * lf, sy * 0.26 * lf, h / 2), (0.025, 0.025, h / 2), 0.006)))
    parts.append(("toit", BOIS, boite((0, 0, h + 0.04), (0.70 * lf, 0.30 * lf, 0.04), 0.010)))
    return parts, 0.012, ((-0.70, -0.30, 0), (0.70, 0.30, h + 0.08))


def tondeuse(p):
    parts = [("corps", VERT, boite((0, 0, 0.200), (0.250, 0.180, 0.120), 0.020))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("roue", NOIR, cylindre((sx * 0.220, sy * 0.160, 0.080), 0.080, 0.030, 0.008, axe="y")))
    parts.append(("poignée", METAL, capsule((-0.380, 0, 0.440), 0.014, 0.180, axe="x")))
    for sy in (-1, 1):
        parts.append(("support", METAL, capsule((-0.220, sy * 0.020, 0.320), 0.014, 0.120)))
    return parts, 0.010, ((-0.57, -0.20, 0), (0.25, 0.20, 0.46))


def pelle(p):
    parts = [("manche", BOIS, capsule((0, 0, 0.400), 0.015, 0.400)),
             ("lame", METAL, boite((0, 0, 0.100), (0.120, 0.030, 0.100), 0.008))]
    return parts, 0.008, ((-0.12, -0.03, 0), (0.12, 0.03, 0.80))


def rateau(p):
    parts = [("manche", BOIS, capsule((0, 0, 0.500), 0.015, 0.500)),
             ("tête", METAL, boite((0, 0, 0.020), (0.200, 0.030, 0.020), 0.006))]
    for x in np.linspace(-0.180, 0.180, 9):
        parts.append(("dent", METAL, boite((x, 0, 0.020), (0.008, 0.020, 0.020), 0.003)))
    return parts, 0.005, ((-0.20, -0.03, 0), (0.20, 0.03, 1.0))


def barbecue(p):
    parts = [("cuve", NOIR, revolution((0, 0, 0.180), [(0, 0.200), (0.02, 0.220), (0.12, 0.240)])),
             ("couvercle", NOIR, revolution((0, 0, 0.300), [(0, 0.240), (0.02, 0.220), (0.08, 0.180)])),
             ("poignée", METAL, tore((0, 0, 0.390), 0.080, 0.010, axe="y"))]
    for s in (-1, 1):
        parts.append(("pied", METAL, boite((s * 0.150, 0, 0.090), (0.020, 0.020, 0.090), 0.005)))
    return parts, 0.010, ((-0.24, -0.24, 0), (0.24, 0.24, 0.48))


def parasol(p):
    h = 1.90 * p.get("hauteur", 1.0)
    parts = [("socle", NOIR, cylindre((0, 0, 0.020), 0.200, 0.020, 0.008)),
             ("mât", METAL, cylindre((0, 0, h / 2), 0.020, h / 2)),
             ("toile", ORANGE, revolution((0, 0, h - 0.20), [(0, 0.040), (0.05, 0.300), (0.12, 0.550)])),
             ("pointe", METAL, sphere((0, 0, h + 0.10), 0.030))]
    return parts, 0.012, ((-0.55, -0.55, 0), (0.55, 0.55, h + 0.13))


def lavabo(p):
    parts = [("pied", BLANC, cylindre((0, 0, 0.275), 0.100, 0.275, 0.012)),
             ("vasque", BLANC, revolution((0, 0, 0.540), [(0, 0.100), (0.02, 0.180), (0.08, 0.220)])),
             ("robinet", METAL, capsule((0, -0.120, 0.660), 0.012, 0.060))]
    return parts, 0.010, ((-0.22, -0.22, 0), (0.22, 0.22, 0.74))


def baignoire(p):
    parts = [("baignoire", BLANC, boite((0, 0, 0.250), (0.750, 0.350, 0.250), 0.120)),
             ("robinet", METAL, capsule((0, -0.300, 0.480), 0.015, 0.060))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", METAL, cylindre((sx * 0.650, sy * 0.280, 0.060), 0.040, 0.060, 0.010)))
    return parts, 0.030, ((-0.75, -0.35, 0), (0.75, 0.35, 0.50))


def douche(p):
    parts = [("receveur", BLANC, boite((0, 0, 0.040), (0.450, 0.450, 0.040), 0.015)),
             ("colonne", METAL, boite((-0.400, 0, 0.950), (0.040, 0.040, 0.950), 0.008)),
             ("bras", METAL, capsule((-0.200, 0, 1.880), 0.015, 0.200, axe="x")),
             ("pommeau", METAL, cylindre((-0.220, 0, 1.860), 0.120, 0.015, 0.010))]
    return parts, 0.015, ((-0.45, -0.45, 0), (0.45, 0.45, 1.91))


def toilette(p):
    parts = [("pied", BLANC, cylindre((0, 0.050, 0.090), 0.120, 0.090, 0.010)),
             ("cuvette", BLANC, boite((0, 0.050, 0.200), (0.180, 0.220, 0.180), 0.100)),
             ("réservoir", BLANC, boite((0, -0.250, 0.500), (0.180, 0.080, 0.250), 0.020)),
             ("lien", BLANC, boite((0, -0.100, 0.330), (0.120, 0.120, 0.080), 0.020)),
             ("abattant", BLANC, boite((0, 0.050, 0.390), (0.170, 0.200, 0.020), 0.015))]
    return parts, 0.015, ((-0.18, -0.33, 0), (0.18, 0.27, 0.75))


def bidet(p):
    parts = [("pied", BLANC, cylindre((0, 0.050, 0.090), 0.110, 0.090, 0.010)),
             ("cuvette", BLANC, boite((0, 0.050, 0.230), (0.180, 0.220, 0.150), 0.100)),
             ("robinet", METAL, capsule((0, -0.140, 0.380), 0.012, 0.040))]
    return parts, 0.015, ((-0.18, -0.22, 0), (0.18, 0.27, 0.40))


def meuble_vasque(p):
    parts, k, (lo, hi) = _caisson(p, 0.80, 0.90, 0.45, tiroirs=2)
    zt = 0.04 + 0.80 * p.get("hauteur", 1.0)
    parts.append(("vasque", BLANC, revolution((0, 0, zt - 0.03), [(0, 0.120), (0.02, 0.180), (0.07, 0.200)], mur=0.010, fond=0.020)))
    parts.append(("robinet", METAL, capsule((0, -0.140, zt + 0.02), 0.012, 0.050)))
    return parts, k, ((-0.45 * p.get("largeur", 1.0), -0.24, 0), (0.45 * p.get("largeur", 1.0), 0.24, zt + 0.08))


def porte_serviette(p):
    parts = [("barre", METAL, capsule((0, 0, 0.800), 0.012, 0.350, axe="x")),
             ("montant", METAL, boite((-0.350, 0, 0.400), (0.018, 0.018, 0.400), 0.005)),
             ("montant", METAL, boite((0.350, 0, 0.400), (0.018, 0.018, 0.400), 0.005))]
    return parts, 0.006, ((-0.37, -0.02, 0), (0.37, 0.02, 0.815))


def brosse_a_dents(p):
    parts = [("manche", (0.25, 0.55, 0.85), capsule((0.075, 0, 0.015), 0.012, 0.075, axe="x")),
             ("tête", (0.25, 0.55, 0.85), boite((0.180, 0, 0.015), (0.040, 0.015, 0.012), 0.005)),
             ("soies", BLANC, boite((0.180, 0, 0.035), (0.035, 0.012, 0.012), 0.004))]
    return parts, 0.004, ((0.0, -0.015, 0), (0.22, 0.015, 0.047))


def savon(p):
    return [("savon", BLANC, boite((0, 0, 0.020), (0.080, 0.050, 0.020), 0.015))], 0.010, \
        ((-0.08, -0.05, 0), (0.08, 0.05, 0.04))


def poubelle(p):
    parts = [("corps", METAL, cylindre((0, 0, 0.200), 0.140, 0.200, 0.012)),
             ("couvercle", NOIR, cylindre((0, 0, 0.410), 0.150, 0.020, 0.008)),
             ("pédale", NOIR, boite((0, 0.150, 0.030), (0.040, 0.020, 0.015), 0.005)),
             ("poignée", METAL, capsule((-0.150, 0, 0.300), 0.010, 0.050))]
    return parts, 0.008, ((-0.15, -0.14, 0), (0.15, 0.17, 0.43))


def balance(p):
    parts = [("base", METAL, boite((0, 0, 0.020), (0.150, 0.150, 0.020), 0.008)),
             ("plateau", (0.78, 0.88, 0.95), boite((0, 0, 0.045), (0.130, 0.130, 0.010), 0.005)),
             ("écran", NOIR, boite((0, -0.150, 0.060), (0.060, 0.012, 0.030), 0.005))]
    return parts, 0.008, ((-0.15, -0.16, 0), (0.15, 0.15, 0.07))


def valise(p):
    parts = [("valise", MARINE, boite((0, 0, 0.180), (0.280, 0.180, 0.180), 0.040)),
             ("poignée", NOIR, tore((0, 0, 0.360), 0.080, 0.012, axe="y")),
             ("poignée", METAL, capsule((0.080, 0, 0.400), 0.010, 0.080))]
    for s in (-1, 1):
        parts.append(("roue", NOIR, cylindre((s * 0.200, 0, 0.040), 0.040, 0.020, 0.006, axe="y")))
    return parts, 0.012, ((-0.28, -0.18, 0), (0.28, 0.18, 0.48))


def sac_a_dos(p):
    parts = [("sac", MARINE, boite((0, 0, 0.250), (0.200, 0.120, 0.250), 0.060)),
             ("poche", MARINE, boite((0, 0.130, 0.160), (0.150, 0.030, 0.100), 0.030)),
             ("poignée", TISSU, tore((0, 0, 0.500), 0.060, 0.012, axe="y"))]
    for s in (-1, 1):
        parts.append(("bretelle", TISSU, capsule((s * 0.120, -0.130, 0.280), 0.015, 0.150)))
    return parts, 0.015, ((-0.20, -0.145, 0), (0.20, 0.16, 0.572))


def sac_a_main(p):
    parts = [("sac", TISSU, boite((0, 0, 0.150), (0.220, 0.100, 0.150), 0.040)),
             ("poignée", BOIS_FONCE, tore((0, 0, 0.300), 0.120, 0.012, axe="y"))]
    return parts, 0.012, ((-0.22, -0.10, 0), (0.22, 0.10, 0.432))


def cartable(p):
    parts = [("cartable", BOIS_FONCE, boite((0, 0, 0.150), (0.220, 0.120, 0.150), 0.030)),
             ("rabat", BOIS_FONCE, boite((0, 0.120, 0.220), (0.220, 0.020, 0.080), 0.020)),
             ("poignée", METAL, tore((0, 0, 0.300), 0.070, 0.012, axe="y"))]
    return parts, 0.012, ((-0.22, -0.12, 0), (0.22, 0.14, 0.382))


def portefeuille(p):
    return [("portefeuille", BOIS_FONCE, boite((0, 0, 0.012), (0.110, 0.080, 0.012), 0.008)),
            ("carte", BLANC, boite((0, 0.040, 0.024), (0.090, 0.030, 0.004), 0.002))], 0.006, \
        ((-0.11, -0.08, 0), (0.11, 0.08, 0.028))


def parapluie(p):
    parts = [("mât", METAL, capsule((0, 0, 0.450), 0.012, 0.450)),
             ("poignée", BOIS_FONCE, tore((0.060, 0, 0.060), 0.050, 0.010, axe="y")),
             ("toile", NOIR, revolution((0, 0, 0.700), [(0, 0.050), (0.04, 0.300), (0.10, 0.300)])),
             ("pointe", METAL, sphere((0, 0, 0.950), 0.020))]
    return parts, 0.010, ((-0.30, -0.30, 0), (0.30, 0.30, 0.97))


def chapeau(p):
    parts = [("bord", BOIS_FONCE, cylindre((0, 0, 0.010), 0.220, 0.010, 0.005)),
             ("calotte", BOIS_FONCE, cylindre((0, 0, 0.110), 0.120, 0.100, 0.020)),
             ("ruban", NOIR, tore((0, 0, 0.030), 0.120, 0.010, axe="z"))]
    return parts, 0.008, ((-0.22, -0.22, 0), (0.22, 0.22, 0.21))


def casquette(p):
    parts = [("calotte", TISSU, sphere((0, 0, 0.110), 0.110)),
             ("visière", TISSU, boite((0, 0.150, 0.060), (0.130, 0.100, 0.015), 0.010))]
    return parts, 0.012, ((-0.11, -0.11, 0), (0.11, 0.25, 0.22))


def lunettes(p):
    parts = []
    for s in (-1, 1):
        parts.append(("verre", NOIR, tore((s * 0.060, 0, 0.045), 0.035, 0.008, axe="y")))
        parts.append(("branche", NOIR, capsule((s * 0.095, 0.050, 0.045), 0.006, 0.050, axe="y")))
    parts.append(("pont", NOIR, capsule((0, 0, 0.045), 0.006, 0.030, axe="x")))
    return parts, 0.004, ((-0.10, -0.03, 0), (0.10, 0.10, 0.09))


def montre(p):
    parts = [("boîtier", METAL, cylindre((0, 0, 0.012), 0.035, 0.012, 0.005)),
             ("bracelet", NOIR, tore((0, 0, 0.012), 0.060, 0.012, axe="z")),
             ("couronne", METAL, cylindre((0.040, 0, 0.012), 0.008, 0.008, 0.003, axe="x"))]
    return parts, 0.004, ((-0.072, -0.072, 0), (0.072, 0.072, 0.024))


def cintre(p):
    parts = [("barre", BOIS, capsule((0, 0, 0.020), 0.012, 0.200, axe="x")),
             ("crochet", METAL, capsule((0, 0, 0.080), 0.008, 0.060)),
             ("épaule", BOIS, boite((0.140, 0, 0.020), (0.060, 0.010, 0.010), 0.004)),
             ("épaule", BOIS, boite((-0.140, 0, 0.020), (0.060, 0.010, 0.010), 0.004))]
    return parts, 0.005, ((-0.22, -0.02, 0), (0.22, 0.02, 0.14))


def ceinture(p):
    parts = [("ceinture", BOIS_FONCE, tore((0, 0, 0.015), 0.160, 0.015, axe="z")),
             ("boucle", METAL, boite((0.160, 0, 0.015), (0.030, 0.025, 0.020), 0.006))]
    return parts, 0.004, ((-0.175, -0.175, 0), (0.19, 0.175, 0.035))


def chaussure(p):
    return _chaussure_dim(p, 0.32, 0.13, 0.10, NOIR)


def basket(p):
    parts, k, (lo, hi) = _chaussure_dim(p, 0.34, 0.14, 0.12, BLANC)
    parts.append(("bande", (0.85, 0.20, 0.18), boite((0.02, 0, 0.070), (0.050, 0.072, 0.010), 0.004)))
    return parts, k, (lo, hi)


def botte(p):
    return _chaussure_dim(p, 0.30, 0.13, 0.30, BOIS_FONCE)


def pantoufle(p):
    return _chaussure_dim(p, 0.28, 0.14, 0.07, TISSU)


def tapis(p):
    return [("tapis", MARINE, boite((0, 0, 0.012), (0.400, 0.600, 0.012), 0.008)),
            ("motif", BLANC, boite((0, 0, 0.024), (0.320, 0.500, 0.004), 0.002))], 0.004, \
        ((-0.40, -0.60, 0), (0.40, 0.60, 0.028))


def coussin(p):
    return [("coussin", TISSU, boite((0, 0, 0.100), (0.200, 0.200, 0.100), 0.080))], 0.030, \
        ((-0.20, -0.20, 0), (0.20, 0.20, 0.20))


def ballon(p):
    return [("ballon", ORANGE, sphere((0, 0, 0.120), 0.120))], 0.010, \
        ((-0.12, -0.12, 0), (0.12, 0.12, 0.24))


def jeu_de_construction(p):
    parts = []
    for i, (x, z) in enumerate(((-0.10, 0.060), (0.10, 0.060), (-0.05, 0.180), (0.05, 0.300))):
        parts.append(("brique", (0.85, 0.30, 0.20) if i % 2 else (0.20, 0.45, 0.75), boite((x, 0, z), (0.100, 0.100, 0.060), 0.012)))
    return parts, 0.010, ((-0.20, -0.10, 0), (0.20, 0.10, 0.36))


def ours_en_peluche(p):
    parts = [("corps", BOIS_FONCE, sphere((0, 0, 0.300), 0.140)),
             ("tête", BOIS_FONCE, sphere((0, 0, 0.500), 0.110)),
             ("museau", BLANC, sphere((0, 0.100, 0.480), 0.050))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("patte", BOIS_FONCE, cylindre((sx * 0.080, sy * 0.080, 0.090), 0.035, 0.090, 0.010)))
        parts.append(("oreille", BOIS_FONCE, sphere((sx * 0.080, 0, 0.590), 0.040)))
        parts.append(("bras", BOIS_FONCE, sphere((sx * 0.150, 0, 0.320), 0.060)))
    return parts, 0.015, ((-0.21, -0.11, 0), (0.21, 0.11, 0.63))


def voiture_jouet(p):
    return _vehicule_dim(p, 0.50, 0.25, 0.28, ORANGE, vitres=False)


def train_jouet(p):
    parts = [("châssis", NOIR, boite((0, 0, 0.080), (0.300, 0.100, 0.080), 0.012)),
             ("cabine", (0.80, 0.20, 0.18), boite((-0.150, 0, 0.220), (0.120, 0.090, 0.140), 0.015)),
             ("chaudière", NOIR, cylindre((0.150, 0, 0.200), 0.080, 0.120, 0.010, axe="x")),
             ("cheminée", METAL, cylindre((0.200, 0, 0.340), 0.040, 0.120, 0.008))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("roue", METAL, cylindre((sx * 0.180, sy * 0.070, 0.060), 0.060, 0.020, 0.006, axe="y")))
    return parts, 0.010, ((-0.30, -0.10, 0), (0.30, 0.10, 0.46))


def avion_jouet(p):
    parts = [("fuselage", BLANC, capsule((0, 0, 0.150), 0.060, 0.300, axe="x")),
             ("aile", BLANC, boite((0, 0, 0.150), (0.120, 0.400, 0.020), 0.010)),
             ("queue", BLANC, boite((-0.300, 0, 0.250), (0.050, 0.020, 0.100), 0.010)),
             ("stabilisateur", BLANC, boite((-0.300, 0, 0.160), (0.050, 0.120, 0.015), 0.008)),
             ("train", NOIR, boite((0, 0, 0.050), (0.100, 0.030, 0.050), 0.008))]
    return parts, 0.010, ((-0.36, -0.40, 0), (0.36, 0.40, 0.36))


def bateau_jouet(p):
    parts = [("coque", MARINE, boite((0, 0, 0.080), (0.350, 0.120, 0.080), 0.040)),
             ("cabine", BLANC, boite((-0.050, 0, 0.200), (0.150, 0.090, 0.100), 0.020)),
             ("mât", BOIS_FONCE, cylindre((0.150, 0, 0.350), 0.010, 0.200)),
             ("voile", BLANC, boite((0.150, 0, 0.400), (0.010, 0.100, 0.120), 0.004))]
    return parts, 0.010, ((-0.35, -0.12, 0), (0.35, 0.12, 0.56))


def toupie(p):
    parts = [("toupie", ORANGE, revolution((0, 0, 0), [(0, 0.015), (0.03, 0.090), (0.08, 0.120), (0.14, 0.060), (0.16, 0.020)])),
             ("tige", METAL, cylindre((0, 0, 0.200), 0.012, 0.040)),
             ("bouton", METAL, sphere((0, 0, 0.245), 0.020))]
    return parts, 0.008, ((-0.12, -0.12, 0), (0.12, 0.12, 0.265))


def puzzle(p):
    parts = [("plaque", BLANC, boite((0, 0, 0.012), (0.250, 0.180, 0.012), 0.008))]
    for x, y in ((-0.150, -0.080), (0.0, 0.080), (0.150, -0.080), (-0.080, 0.100)):
        parts.append(("bouton", ORANGE, cylindre((x, y, 0.034), 0.030, 0.020, 0.005)))
    return parts, 0.005, ((-0.25, -0.18, 0), (0.25, 0.18, 0.054))


def des(p):
    parts = [("dé", BLANC, boite((0, 0, 0.050), (0.050, 0.050, 0.050), 0.012))]
    for x, y in ((-0.020, -0.020), (0.020, 0.020)):
        parts.append(("point", NOIR, sphere((x, y, 0.099), 0.008)))
    parts.append(("point", NOIR, sphere((0, 0.099, 0.050), 0.008)))
    return parts, 0.005, ((-0.05, -0.05, 0), (0.05, 0.05, 0.10))


def voiture(p):
    return _vehicule_dim(p, 1.80, 0.80, 0.85, ORANGE)


def camion(p):
    parts, k, (lo, hi) = _vehicule_dim(p, 2.20, 0.90, 1.20, BLANC)
    parts.append(("cargaison", MARINE, boite((-0.500, 0, 0.800), (0.700, 0.450, 0.350), 0.020)))
    return parts, k, ((-1.10, -0.47, 0), (1.10, 0.47, 1.20))


def bus(p):
    parts, k, (lo, hi) = _vehicule_dim(p, 2.60, 1.00, 2.20, ORANGE)
    for s in (-1, 1):
        for x in (-0.80, -0.20, 0.40):
            parts.append(("vitre", (0.55, 0.72, 0.85), boite((x, s * 0.480, 1.450), (0.200, 0.012, 0.180), 0.008)))
    return parts, k, ((-1.30, -0.52, 0), (1.30, 0.52, 2.20))


def velo(p):
    parts = [("roue", NOIR, tore((-0.350, 0, 0.200), 0.180, 0.025, axe="y")),
             ("roue", NOIR, tore((0.350, 0, 0.200), 0.180, 0.025, axe="y")),
             ("cadre", METAL, capsule((0, 0, 0.250), 0.020, 0.300, axe="x")),
             ("selle", NOIR, boite((-0.100, 0, 0.520), (0.100, 0.050, 0.020), 0.015)),
             ("tige de selle", METAL, capsule((-0.100, 0, 0.400), 0.020, 0.120)),
             ("guidon", METAL, capsule((0.280, 0, 0.540), 0.015, 0.120, axe="y")),
             ("fourche", METAL, capsule((0.280, 0, 0.380), 0.015, 0.140))]
    return parts, 0.010, ((-0.53, -0.14, 0), (0.53, 0.14, 0.56))


def trottinette(p):
    parts = [("plateau", METAL, boite((0, 0, 0.060), (0.300, 0.080, 0.030), 0.008)),
             ("roue", NOIR, cylindre((-0.280, 0, 0.060), 0.060, 0.020, 0.008, axe="y")),
             ("roue", NOIR, cylindre((0.280, 0, 0.060), 0.060, 0.020, 0.008, axe="y")),
             ("colonne", METAL, capsule((0.280, 0, 0.350), 0.015, 0.300)),
             ("guidon", METAL, capsule((0.280, 0, 0.650), 0.012, 0.120, axe="y"))]
    return parts, 0.010, ((-0.34, -0.12, 0), (0.34, 0.12, 0.67))


# -*- coding: utf-8 -*-
# Helpers supplémentaires pour le lot 3
def _vase_solide(profile, couleur, cap=None, raccord=0.008):
    parts = [("corps", couleur, revolution((0, 0, 0), profile))]
    top = profile[-1][0]
    r = max(rr for _, rr in profile)
    if cap is not None:
        ccol, ch, cr = cap
        parts.append(("couvercle", ccol, cylindre((0, 0, top + ch / 2 - 0.008), cr, ch / 2, 0.005)))
        top += ch - 0.008
    return parts, raccord, ((-r, -r, 0), (r, r, top))


def _plateau_sur_pieds(z, w, d, ep, couleur, pied_couleur, pieds=4):
    parts = [("plateau", couleur, boite((0, 0, z), (w / 2, d / 2, ep / 2), 0.010))]
    h = z - ep / 2 + 0.02
    for x in (-w / 2 + 0.05, w / 2 - 0.05):
        for y in (-d / 2 + 0.05, d / 2 - 0.05):
            parts.append(("pied", pied_couleur, boite((x, y, h / 2), (0.025, 0.025, h / 2), 0.006)))
    return parts, 0.010, ((-w / 2, -d / 2, 0), (w / 2, d / 2, z + ep / 2))


# --- Mobilier (24) -----------------------------------------------------------
def gueridon(p):
    return _table_dim(p, 0.55, 0.50, 0.50, rond=True)


def banquette(p):
    return _siege_dim(p, 0.42, 1.40, 0.50, dossier_h=0.35)


def banc_public(p):
    parts = [("assise", BOIS, boite((0, 0, 0.42), (0.75, 0.20, 0.035), 0.010)),
             ("dossier", BOIS, boite((0, -0.18, 0.63), (0.75, 0.030, 0.20), 0.010))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", METAL, boite((sx * 0.65, sy * 0.15, 0.20), (0.030, 0.030, 0.20), 0.006)))
    return parts, 0.012, ((-0.78, -0.21, 0), (0.78, 0.21, 0.83))


def chaise_empilable(p):
    return _siege_dim(p, 0.45, 0.45, 0.45, dossier_h=0.42)


def chaise_enfant(p):
    return _siege_dim(p, 0.28, 0.32, 0.30, dossier_h=0.28)


def transat(p):
    parts = [("assise", TISSU, boite((0, 0.10, 0.22), (0.30, 0.45, 0.040), 0.020)),
             ("dossier", TISSU, boite((0, -0.36, 0.42), (0.30, 0.040, 0.26), 0.020)),
             ("repose-jambes", TISSU, boite((0, 0.55, 0.28), (0.28, 0.12, 0.030), 0.015))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", METAL, boite((sx * 0.26, sy * 0.35, 0.10), (0.020, 0.020, 0.10), 0.005)))
    return parts, 0.020, ((-0.32, -0.40, 0), (0.32, 0.68, 0.70))


def hamac(p):
    parts = [("poteau", BOIS_FONCE, cylindre((s * 0.60, 0, 0.60), 0.050, 0.60, 0.008)) for s in (-1, 1)]
    parts.append(("toile", TISSU, capsule((0, 0, 0.55), 0.10, 0.55, axe="x")))
    return parts, 0.015, ((-0.65, -0.10, 0), (0.65, 0.10, 1.20))


def vaisselier(p):
    return _caisson(p, 1.80, 1.00, 0.40, portes=2)


def semainier(p):
    return _caisson(p, 1.20, 0.45, 0.35, tiroirs=7)


def chiffonnier(p):
    return _caisson(p, 1.00, 0.55, 0.40, tiroirs=4)


def meuble_entree(p):
    return _caisson(p, 0.90, 0.90, 0.35, portes=2)


def meuble_angle(p):
    parts = [("corps", BOIS, boite((-0.20, 0, 0.45), (0.35, 0.20, 0.45), 0.012)),
             ("corps", BOIS, boite((0.25, -0.20, 0.45), (0.20, 0.35, 0.45), 0.012))]
    return parts, 0.012, ((-0.55, -0.55, 0), (0.45, 0.20, 0.90))


def desserte(p):
    return _caisson(p, 0.75, 0.70, 0.40, portes=2)


def table_dehors(p):
    return _table_dim(p, 0.70, 1.00, 0.60)


def table_pliante(p):
    return _table_dim(p, 0.70, 0.80, 0.60)


def table_bistrot(p):
    return _table_dim(p, 0.75, 0.60, 0.60, rond=True)


def lit_enfant(p):
    return _lit_dim(p, 0.55)


def lit_banquette(p):
    return _lit_dim(p, 0.65)


def tete_de_lit(p):
    parts = [("panneau", BOIS_FONCE, boite((0, 0, 0.60), (0.75, 0.04, 0.60), 0.020))]
    for sx in (-1, 1):
        parts.append(("pied", BOIS_FONCE, boite((sx * 0.70, 0, 0.10), (0.04, 0.04, 0.10), 0.006)))
    return parts, 0.012, ((-0.79, -0.04, 0), (0.79, 0.04, 1.20))


def sommier(p):
    parts = [("cadre", BOIS, boite((0, 0, 0.12), (0.75, 1.00, 0.040), 0.010))]
    for y in np.linspace(-0.85, 0.85, 7):
        parts.append(("lame", BOIS_FONCE, boite((0, y, 0.17), (0.72, 0.020, 0.020), 0.005)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", BOIS_FONCE, boite((sx * 0.70, sy * 0.95, 0.06), (0.030, 0.030, 0.06), 0.005)))
    return parts, 0.010, ((-0.75, -1.00, 0), (0.75, 1.00, 0.19))


def penderie(p):
    return _caisson(p, 1.90, 1.00, 0.55, portes=2)


def vestiaire(p):
    parts = [("cote", BOIS, boite((s * 0.55, 0, 0.95), (0.030, 0.30, 0.95), 0.008)) for s in (-1, 1)]
    parts.append(("fond", BOIS_FONCE, boite((0, 0.28, 0.95), (0.55, 0.020, 0.95), 0.008)))
    parts.append(("haut", BOIS, boite((0, 0, 1.90), (0.55, 0.30, 0.030), 0.008)))
    parts.append(("barre", METAL, cylindre((0, 0, 1.70), 0.015, 0.53, axe="x")))
    parts.append(("socle", BOIS_FONCE, boite((0, 0, 0.04), (0.55, 0.30, 0.040), 0.006)))
    return parts, 0.010, ((-0.58, -0.30, 0), (0.58, 0.30, 1.93))


def comptoir(p):
    parts = [("plateau", BOIS, boite((0, 0, 1.05), (0.90, 0.35, 0.040), 0.010)),
             ("facade", BOIS_FONCE, boite((0, 0.30, 0.55), (0.88, 0.030, 0.55), 0.008))]
    for s in (-1, 1):
        parts.append(("cote", BOIS_FONCE, boite((s * 0.87, 0, 0.55), (0.030, 0.35, 0.55), 0.008)))
    return parts, 0.010, ((-0.90, -0.35, 0), (0.90, 0.33, 1.09))


def etagere_murale(p):
    return _etagere_dim(p, 0.80, 0.80, 0.18, 3)


# --- Cuisine (22) ------------------------------------------------------------
def poivrier(p):
    parts = [("corps", BOIS_FONCE, revolution((0, 0, 0), [(0, 0.030), (0.02, 0.040), (0.10, 0.035)])),
             ("bouton", METAL, sphere((0, 0, 0.11), 0.025))]
    return parts, 0.006, ((-0.04, -0.04, 0), (0.04, 0.04, 0.135))


def saliere(p):
    return _vase_solide([(0, 0.030), (0.02, 0.045), (0.08, 0.040)], BLANC, cap=(METAL, 0.020, 0.035))


def moutardier(p):
    return _vase_solide([(0, 0.030), (0.02, 0.045), (0.07, 0.045), (0.09, 0.030)],
                        (0.85, 0.75, 0.20), cap=(BOIS_FONCE, 0.018, 0.032))


def huilier(p):
    return _flacon_dim([(0, 0.035), (0.02, 0.050), (0.12, 0.045), (0.16, 0.020), (0.18, 0.018)],
                       (0.55, 0.70, 0.30), BOIS_FONCE, 0.025, 0.020)


def vinaigrier(p):
    return _flacon_dim([(0, 0.040), (0.02, 0.055), (0.14, 0.050), (0.18, 0.022), (0.20, 0.020)],
                       (0.70, 0.55, 0.30), METAL, 0.025, 0.022)


def sucrier(p):
    parts = [("corps", BLANC, revolution((0, 0, 0), [(0, 0.050), (0.02, 0.080), (0.10, 0.090)])),
             ("couvercle", BLANC, revolution((0, 0, 0.090), [(0, 0.092), (0.02, 0.070), (0.04, 0.030)])),
             ("bouton", METAL, sphere((0, 0, 0.140), 0.018))]
    for s in (-1, 1):
        parts.append(("anse", BLANC, tore((s * 0.095, 0, 0.060), 0.025, 0.008, axe="y")))
    return parts, 0.008, ((-0.12, -0.10, 0), (0.12, 0.10, 0.16))


def ramequin(p):
    return [("ramequin", BLANC, revolution((0, 0, 0), [(0, 0.035), (0.02, 0.060), (0.06, 0.065)]))], 0.006, \
        ((-0.065, -0.065, 0), (0.065, 0.065, 0.06))


def cocotte(p):
    parts = [("corps", (0.80, 0.20, 0.18), revolution((0, 0, 0), [(0, 0.080), (0.02, 0.110), (0.14, 0.110)])),
             ("couvercle", (0.80, 0.20, 0.18), revolution((0, 0, 0.135), [(0, 0.112), (0.02, 0.100), (0.04, 0.060)])),
             ("bouton", METAL, sphere((0, 0, 0.185), 0.020))]
    for s in (-1, 1):
        parts.append(("poignee", METAL, tore((s * 0.115, 0, 0.080), 0.028, 0.010, axe="y")))
    return parts, 0.008, ((-0.145, -0.115, 0), (0.145, 0.115, 0.20))


def sauteuse(p):
    parts = [("cuve", METAL, revolution((0, 0, 0), [(0, 0.090), (0.02, 0.120), (0.06, 0.125)])),
             ("manche", NOIR, capsule((0.22, 0, 0.060), 0.015, 0.10, axe="x"))]
    return parts, 0.008, ((-0.125, -0.125, 0), (0.335, 0.125, 0.075))


def wok(p):
    parts = [("cuve", NOIR, revolution((0, 0, 0), [(0, 0.060), (0.03, 0.120), (0.08, 0.140)]))]
    for s in (-1, 1):
        parts.append(("poignee", METAL, capsule((s * 0.16, 0, 0.080), 0.012, 0.040, axe="x")))
    return parts, 0.008, ((-0.20, -0.14, 0), (0.20, 0.14, 0.08))


def marmite(p):
    parts = [("corps", METAL, revolution((0, 0, 0), [(0, 0.090), (0.02, 0.120), (0.20, 0.120)])),
             ("couvercle", METAL, revolution((0, 0, 0.195), [(0, 0.122), (0.02, 0.105), (0.05, 0.060)])),
             ("bouton", NOIR, sphere((0, 0, 0.255), 0.020))]
    for s in (-1, 1):
        parts.append(("poignee", METAL, tore((s * 0.125, 0, 0.100), 0.030, 0.010, axe="y")))
    return parts, 0.008, ((-0.155, -0.125, 0), (0.155, 0.125, 0.275))


def poissonniere(p):
    parts = [("cuve", METAL, boite((0, 0, 0.070), (0.20, 0.12, 0.070), 0.050)),
             ("couvercle", METAL, boite((0, 0, 0.140), (0.21, 0.13, 0.020), 0.015))]
    for s in (-1, 1):
        parts.append(("poignee", METAL, tore((s * 0.21, 0, 0.080), 0.028, 0.010, axe="y")))
    return parts, 0.012, ((-0.24, -0.13, 0), (0.24, 0.13, 0.16))


def couscoussier(p):
    parts = [("marmite", METAL, revolution((0, 0, 0), [(0, 0.080), (0.02, 0.100), (0.14, 0.100)])),
             ("panier", METAL, revolution((0, 0, 0.140), [(0, 0.100), (0.02, 0.095), (0.14, 0.095)])),
             ("couvercle", METAL, revolution((0, 0, 0.275), [(0, 0.095), (0.02, 0.080), (0.04, 0.040)])),
             ("bouton", NOIR, sphere((0, 0, 0.320), 0.015))]
    return parts, 0.008, ((-0.10, -0.10, 0), (0.10, 0.10, 0.335))


def planche_a_fromage(p):
    parts = [("planche", BOIS, boite((0, 0, 0.015), (0.20, 0.12, 0.015), 0.008)),
             ("poignee", BOIS, boite((0.24, 0, 0.015), (0.05, 0.03, 0.015), 0.008))]
    return parts, 0.006, ((-0.20, -0.12, 0), (0.29, 0.12, 0.03))


def rape(p):
    parts = [("corps", METAL, boite((0, 0, 0.10), (0.06, 0.06, 0.10), 0.010)),
             ("poignee", NOIR, capsule((0, 0, 0.22), 0.018, 0.06))]
    return parts, 0.008, ((-0.06, -0.06, 0), (0.06, 0.06, 0.28))


def presse_ail(p):
    parts = [("bras", METAL, boite((0, 0, 0.020), (0.10, 0.020, 0.020), 0.008)),
             ("bras", METAL, boite((0, 0, 0.080), (0.10, 0.020, 0.020), 0.008)),
             ("pivot", METAL, cylindre((0.10, 0, 0.050), 0.020, 0.060, 0.005, axe="x"))]
    return parts, 0.006, ((-0.10, -0.02, 0), (0.12, 0.02, 0.10))


def ouvre_bouteille(p):
    parts = [("manche", METAL, boite((0, 0, 0.015), (0.08, 0.015, 0.015), 0.006)),
             ("crochet", METAL, capsule((0.09, 0, 0.025), 0.012, 0.020, axe="x"))]
    return parts, 0.005, ((-0.08, -0.015, 0), (0.12, 0.015, 0.04))


def tire_bouchon(p):
    parts = [("corps", METAL, boite((0, 0, 0.050), (0.03, 0.02, 0.050), 0.008)),
             ("levier", METAL, boite((0.08, 0, 0.100), (0.08, 0.015, 0.015), 0.006)),
             ("vis", METAL, cylindre((0, 0, 0.015), 0.008, 0.030, 0.003))]
    return parts, 0.005, ((-0.03, -0.02, 0), (0.16, 0.02, 0.115))


def decapsuleur(p):
    parts = [("manche", METAL, boite((0, 0, 0.012), (0.06, 0.012, 0.012), 0.005)),
             ("crochet", METAL, capsule((0.07, 0, 0.020), 0.010, 0.015, axe="x"))]
    return parts, 0.004, ((-0.06, -0.012, 0), (0.095, 0.012, 0.032))


def emporte_piece(p):
    parts = [("poignee", METAL, tore((0, 0, 0.050), 0.050, 0.010, axe="z")),
             ("coupe", METAL, cylindre((0, 0, 0.025), 0.045, 0.025, 0.004))]
    return parts, 0.005, ((-0.06, -0.06, 0), (0.06, 0.06, 0.06))


def moule_a_gateau(p):
    parts = [("moule", METAL, cylindre((0, 0, 0.030), 0.120, 0.030, 0.010)),
             ("bord", METAL, tore((0, 0, 0.060), 0.110, 0.012, axe="z"))]
    return parts, 0.008, ((-0.12, -0.12, 0), (0.12, 0.12, 0.072))


def soupiere(p):
    parts = [("corps", BLANC, revolution((0, 0, 0), [(0, 0.070), (0.02, 0.110), (0.12, 0.120)])),
             ("couvercle", BLANC, revolution((0, 0, 0.115), [(0, 0.122), (0.02, 0.100), (0.05, 0.050)])),
             ("bouton", METAL, sphere((0, 0, 0.180), 0.020))]
    for s in (-1, 1):
        parts.append(("anse", BLANC, tore((s * 0.125, 0, 0.070), 0.030, 0.010, axe="y")))
    return parts, 0.008, ((-0.155, -0.125, 0), (0.155, 0.125, 0.20))


# --- Électronique et bureau (18) --------------------------------------------
def scanner(p):
    parts = [("base", BLANC, boite((0, 0, 0.035), (0.20, 0.28, 0.035), 0.012)),
             ("couvercle", (0.70, 0.75, 0.80), boite((0, 0, 0.080), (0.20, 0.28, 0.015), 0.010)),
             ("charniere", METAL, capsule((0, -0.28, 0.060), 0.012, 0.10, axe="x"))]
    return parts, 0.008, ((-0.20, -0.28, 0), (0.20, 0.28, 0.10))


def photocopieur(p):
    parts = [("corps", BLANC, boite((0, 0, 0.35), (0.28, 0.24, 0.35), 0.020)),
             ("plateau", BLANC, boite((0, 0, 0.72), (0.26, 0.22, 0.020), 0.010)),
             ("bac", BLANC, boite((0, 0.26, 0.18), (0.20, 0.06, 0.020), 0.008)),
             ("ecran", NOIR, boite((0.18, -0.24, 0.55), (0.06, 0.010, 0.04), 0.006))]
    return parts, 0.012, ((-0.28, -0.26, 0), (0.28, 0.32, 0.74))


def fax(p):
    parts = [("corps", BLANC, boite((0, 0, 0.08), (0.18, 0.12, 0.08), 0.012)),
             ("combiné", NOIR, boite((-0.18, 0, 0.10), (0.04, 0.10, 0.04), 0.015)),
             ("papier", BLANC, boite((0, 0, 0.165), (0.14, 0.10, 0.010), 0.005))]
    return parts, 0.010, ((-0.22, -0.12, 0), (0.18, 0.12, 0.19))


def modem(p):
    parts = [("corps", NOIR, boite((0, 0, 0.020), (0.12, 0.08, 0.020), 0.008))]
    for s in (-1, 1):
        parts.append(("antenne", NOIR, capsule((s * 0.08, 0, 0.090), 0.008, 0.060)))
    return parts, 0.006, ((-0.12, -0.08, 0), (0.12, 0.08, 0.16))


def routeur(p):
    parts = [("corps", NOIR, boite((0, 0, 0.020), (0.14, 0.09, 0.020), 0.008))]
    for x in (-0.10, 0.0, 0.10):
        parts.append(("antenne", NOIR, capsule((x, 0, 0.100), 0.008, 0.070)))
    return parts, 0.006, ((-0.14, -0.09, 0), (0.14, 0.09, 0.18))


def disque_dur_externe(p):
    parts = [("boitier", NOIR, boite((0, 0, 0.020), (0.10, 0.07, 0.020), 0.010)),
             ("cable", NOIR, capsule((0.16, 0, 0.010), 0.008, 0.060, axe="x"))]
    return parts, 0.006, ((-0.10, -0.07, 0), (0.23, 0.07, 0.04))


def cle_usb(p):
    parts = [("corps", METAL, boite((0, 0, 0.008), (0.040, 0.012, 0.008), 0.004)),
             ("connecteur", METAL, boite((0.055, 0, 0.008), (0.020, 0.010, 0.008), 0.003))]
    return parts, 0.003, ((-0.04, -0.012, 0), (0.075, 0.012, 0.016))


def moniteur(p):
    return _ecran_dim(p, 0.75, 0.45, nom="moniteur")


def manette(p):
    parts = [("corps", NOIR, boite((0, 0, 0.030), (0.10, 0.05, 0.030), 0.020))]
    for s in (-1, 1):
        parts.append(("poignee", NOIR, capsule((s * 0.10, 0.02, 0.035), 0.035, 0.040)))
        parts.append(("stick", NOIR, cylindre((s * 0.05, 0, 0.065), 0.018, 0.015, 0.005)))
    return parts, 0.010, ((-0.15, -0.06, 0), (0.15, 0.08, 0.08))


def console_jeu(p):
    parts = [("corps", NOIR, boite((0, 0, 0.030), (0.15, 0.12, 0.030), 0.015)),
             ("bouton", METAL, cylindre((0.10, 0.08, 0.060), 0.015, 0.008, 0.004))]
    return parts, 0.008, ((-0.15, -0.12, 0), (0.15, 0.12, 0.07))


def platine_vinyle(p):
    parts = [("base", BOIS_FONCE, boite((0, 0, 0.030), (0.20, 0.15, 0.030), 0.012)),
             ("plateau", NOIR, cylindre((0, 0, 0.065), 0.14, 0.010, 0.005)),
             ("bras", METAL, capsule((-0.12, 0.10, 0.075), 0.008, 0.10, axe="x"))]
    return parts, 0.008, ((-0.20, -0.15, 0), (0.20, 0.15, 0.09))


def amplificateur(p):
    parts = [("corps", NOIR, boite((0, 0, 0.060), (0.22, 0.10, 0.060), 0.012)),
             ("afficheur", (0.20, 0.45, 0.70), boite((0, 0, 0.080), (0.08, 0.005, 0.020), 0.003))]
    for s in (-1, 1):
        parts.append(("bouton", METAL, cylindre((s * 0.16, 0.105, 0.060), 0.018, 0.008, 0.004, axe="y")))
    return parts, 0.010, ((-0.22, -0.10, 0), (0.22, 0.115, 0.12))


def table_de_mixage(p):
    parts = [("console", NOIR, boite((0, 0, 0.030), (0.25, 0.15, 0.030), 0.012))]
    for x in np.linspace(-0.20, 0.20, 5):
        parts.append(("fader", METAL, boite((x, 0, 0.070), (0.010, 0.02, 0.012), 0.004)))
    return parts, 0.008, ((-0.25, -0.15, 0), (0.25, 0.15, 0.082))


def pied_de_micro(p):
    parts = [("base", NOIR, cylindre((0, 0, 0.015), 0.12, 0.015, 0.008)),
             ("tige", METAL, capsule((0, 0, 0.30), 0.012, 0.28)),
             ("pince", NOIR, capsule((0.05, 0, 0.58), 0.020, 0.04, axe="x"))]
    return parts, 0.008, ((-0.12, -0.12, 0), (0.12, 0.12, 0.62))


def ring_light(p):
    parts = [("pied", NOIR, cylindre((0, 0, 0.015), 0.15, 0.015, 0.008)),
             ("tige", METAL, capsule((0, 0, 0.30), 0.012, 0.28)),
             ("anneau", BLANC, tore((0, 0, 0.75), 0.18, 0.025, axe="y"))]
    return parts, 0.010, ((-0.20, -0.12, 0), (0.20, 0.12, 0.955))


def trepied_photo(p):
    parts = [("colonne", METAL, cylindre((0, 0, 0.30), 0.012, 0.30, 0.004)),
             ("socle", METAL, cylindre((0, 0, 0.015), 0.10, 0.015, 0.008))]
    for a in (0, 2 * np.pi / 3, 4 * np.pi / 3):
        x, y = 0.16 * np.cos(a), 0.16 * np.sin(a)
        parts.append(("jambe", METAL, capsule((x / 2, y / 2, 0.16), 0.010, 0.15)))
    parts.append(("tete", NOIR, boite((0, 0, 0.62), (0.04, 0.04, 0.02), 0.008)))
    return parts, 0.008, ((-0.20, -0.20, 0), (0.20, 0.20, 0.64))


def drone(p):
    parts = [("corps", NOIR, boite((0, 0, 0.060), (0.10, 0.08, 0.030), 0.015))]
    for sy in (-1, 1):
        parts.append(("bras", NOIR, capsule((0, sy * 0.08, 0.075), 0.012, 0.18, axe="x")))
        for sx in (-1, 1):
            parts.append(("rotor", METAL, cylindre((sx * 0.20, sy * 0.08, 0.085), 0.06, 0.005, 0.003)))
    for sy in (-1, 1):
        parts.append(("patin", NOIR, capsule((0, sy * 0.06, 0.020), 0.015, 0.06, axe="x")))
    return parts, 0.008, ((-0.26, -0.18, 0), (0.26, 0.18, 0.12))


def gps(p):
    parts = [("boitier", NOIR, boite((0, 0, 0.015), (0.07, 0.05, 0.015), 0.008)),
             ("ecran", (0.20, 0.45, 0.70), boite((0, 0, 0.032), (0.06, 0.04, 0.003), 0.002)),
             ("support", NOIR, capsule((0, 0, 0.050), 0.012, 0.030))]
    return parts, 0.006, ((-0.07, -0.05, 0), (0.07, 0.05, 0.09))


# --- Outils (15) -------------------------------------------------------------
def visseuse(p):
    parts = [("corps", (0.95, 0.75, 0.15), boite((0.03, 0, 0.060), (0.10, 0.05, 0.050), 0.015)),
             ("poignee", NOIR, boite((-0.06, 0, 0.110), (0.030, 0.040, 0.100), 0.010)),
             ("mandrin", METAL, cylindre((0.14, 0, 0.060), 0.035, 0.025, 0.006, axe="x")),
             ("foret", METAL, capsule((0.22, 0, 0.060), 0.008, 0.050, axe="x"))]
    return parts, 0.008, ((-0.09, -0.05, 0), (0.28, 0.05, 0.21))


def meuleuse(p):
    parts = [("corps", (0.95, 0.75, 0.15), boite((0, 0, 0.050), (0.12, 0.04, 0.050), 0.012)),
             ("poignee", NOIR, capsule((0.10, 0, 0.100), 0.018, 0.050, axe="x")),
             ("disque", METAL, cylindre((-0.14, 0, 0.085), 0.070, 0.010, 0.005, axe="y"))]
    return parts, 0.008, ((-0.21, -0.07, 0), (0.18, 0.07, 0.12))


def ponceuse(p):
    parts = [("corps", (0.30, 0.45, 0.65), boite((0, 0, 0.050), (0.10, 0.06, 0.040), 0.015)),
             ("semelle", NOIR, boite((0, 0, 0.010), (0.11, 0.07, 0.010), 0.005))]
    return parts, 0.008, ((-0.11, -0.07, 0), (0.11, 0.07, 0.09))


def scie_circulaire(p):
    parts = [("corps", METAL, boite((0, 0, 0.060), (0.12, 0.08, 0.040), 0.012)),
             ("lame", METAL, cylindre((0.10, 0, 0.085), 0.080, 0.006, 0.003, axe="y")),
             ("poignee", NOIR, capsule((-0.10, 0, 0.100), 0.018, 0.050, axe="x"))]
    return parts, 0.008, ((-0.15, -0.08, 0), (0.18, 0.08, 0.12))


def scie_sauteuse(p):
    parts = [("corps", (0.20, 0.45, 0.65), boite((0, 0, 0.060), (0.10, 0.06, 0.040), 0.012)),
             ("lame", METAL, boite((0, 0, 0.015), (0.010, 0.030, 0.020), 0.003))]
    return parts, 0.006, ((-0.10, -0.06, 0), (0.10, 0.06, 0.10))


def rabot(p):
    parts = [("corps", BOIS_FONCE, boite((0, 0, 0.030), (0.15, 0.04, 0.030), 0.008)),
             ("lame", METAL, boite((0.02, 0, 0.058), (0.05, 0.035, 0.005), 0.002)),
             ("poignee", BOIS, boite((-0.12, 0, 0.060), (0.03, 0.03, 0.030), 0.008))]
    return parts, 0.006, ((-0.15, -0.04, 0), (0.15, 0.04, 0.09))


def ciseau_a_bois(p):
    parts = [("manche", BOIS, capsule((-0.08, 0, 0.015), 0.018, 0.060, axe="x")),
             ("lame", METAL, boite((0.05, 0, 0.015), (0.08, 0.012, 0.010), 0.004))]
    return parts, 0.005, ((-0.14, -0.018, 0), (0.13, 0.018, 0.033))


def serre_joint(p):
    parts = [("barre", METAL, boite((0, 0, 0.015), (0.20, 0.012, 0.012), 0.004)),
             ("machoire", METAL, boite((-0.18, 0, 0.060), (0.03, 0.030, 0.040), 0.006)),
             ("machoire", METAL, boite((0.14, 0, 0.060), (0.03, 0.030, 0.040), 0.006)),
             ("poignee", BOIS, capsule((0.22, 0, 0.015), 0.015, 0.040, axe="x"))]
    return parts, 0.006, ((-0.21, -0.03, 0), (0.27, 0.03, 0.10))


def maillet(p):
    parts = [("manche", BOIS, capsule((0, 0, 0.15), 0.015, 0.15)),
             ("tete", BOIS_FONCE, cylindre((0, 0, 0.32), 0.05, 0.06, 0.010, axe="x"))]
    return parts, 0.008, ((-0.05, -0.05, 0), (0.05, 0.05, 0.38))


def burin(p):
    parts = [("manche", BOIS, capsule((0, 0, 0.04), 0.020, 0.04)),
             ("tige", METAL, cylindre((0, 0, 0.14), 0.010, 0.08)),
             ("pointe", METAL, boite((0, 0, 0.23), (0.006, 0.006, 0.015), 0.002))]
    return parts, 0.005, ((-0.02, -0.02, 0), (0.02, 0.02, 0.245))


def lime(p):
    parts = [("manche", BOIS, capsule((-0.10, 0, 0.012), 0.015, 0.050, axe="x")),
             ("lame", METAL, boite((0.05, 0, 0.012), (0.10, 0.008, 0.006), 0.003))]
    return parts, 0.004, ((-0.15, -0.015, 0), (0.15, 0.015, 0.027))


def meche(p):
    parts = [("tige", METAL, cylindre((0, 0, 0.060), 0.008, 0.060)),
             ("pointe", METAL, cylindre((0, 0, 0.130), 0.004, 0.020))]
    return parts, 0.004, ((-0.008, -0.008, 0), (0.008, 0.008, 0.15))


def equerre(p):
    parts = [("regle", METAL, boite((0.10, 0, 0.010), (0.20, 0.015, 0.010), 0.004)),
             ("regle", METAL, boite((-0.10, 0, 0.10), (0.015, 0.015, 0.10), 0.004))]
    return parts, 0.005, ((-0.115, -0.015, 0), (0.30, 0.015, 0.20))


def reglet(p):
    return [("reglet", METAL, boite((0, 0, 0.005), (0.25, 0.02, 0.005), 0.002))], 0.003, \
        ((-0.25, -0.02, 0), (0.25, 0.02, 0.01))


def compas(p):
    parts = [("pivot", METAL, cylindre((0, 0, 0.15), 0.015, 0.020, 0.004, axe="y"))]
    for s in (-1, 1):
        parts.append(("branche", METAL, capsule((s * 0.02, 0, 0.075), 0.008, 0.075)))
    return parts, 0.005, ((-0.03, -0.02, 0), (0.03, 0.02, 0.17))


# --- Jardin (10) -------------------------------------------------------------
def haie(p):
    parts = []
    for x in np.linspace(-0.45, 0.45, 4):
        parts.append(("buis", VERT, sphere((x, 0, 0.22), 0.22)))
    return parts, 0.020, ((-0.67, -0.22, 0), (0.67, 0.22, 0.44))


def potager(p):
    parts = [("bac", BOIS_FONCE, boite((0, 0, 0.15), (0.45, 0.25, 0.15), 0.015)),
             ("terre", BOIS_FONCE, boite((0, 0, 0.28), (0.42, 0.22, 0.020), 0.008))]
    for x in (-0.25, 0, 0.25):
        parts.append(("legume", VERT, sphere((x, 0, 0.34), 0.06)))
    return parts, 0.015, ((-0.45, -0.25, 0), (0.45, 0.25, 0.40))


def serre(p):
    parts = [("socle", BOIS_FONCE, boite((0, 0, 0.04), (0.35, 0.25, 0.04), 0.010)),
             ("paroi", (0.70, 0.85, 0.90), boite((0, 0, 0.30), (0.33, 0.23, 0.26), 0.010)),
             ("toit", (0.70, 0.85, 0.90), boite((0, 0, 0.58), (0.30, 0.20, 0.03), 0.010))]
    return parts, 0.012, ((-0.35, -0.25, 0), (0.35, 0.25, 0.61))


def composteur(p):
    parts = [("bac", VERT, boite((0, 0, 0.30), (0.25, 0.20, 0.30), 0.020)),
             ("couvercle", NOIR, boite((0, 0, 0.62), (0.26, 0.21, 0.020), 0.010)),
             ("trappe", NOIR, boite((0, 0.21, 0.15), (0.15, 0.010, 0.12), 0.005))]
    return parts, 0.012, ((-0.26, -0.21, 0), (0.26, 0.22, 0.64))


def abri_de_jardin(p):
    parts = [("plancher", BOIS_FONCE, boite((0, 0, 0.04), (0.50, 0.40, 0.04), 0.010)),
             ("mur", BOIS, boite((0, 0, 0.55), (0.48, 0.38, 0.50), 0.015)),
             ("toit", NOIR, boite((0, 0, 1.10), (0.55, 0.45, 0.05), 0.015)),
             ("porte", BOIS_FONCE, boite((0, 0.39, 0.40), (0.15, 0.010, 0.35), 0.008))]
    return parts, 0.015, ((-0.55, -0.45, 0), (0.55, 0.45, 1.15))


def nichoir(p):
    parts = [("corps", BOIS, boite((0, 0, 0.12), (0.12, 0.10, 0.12), 0.010)),
             ("toit", BOIS_FONCE, boite((0, 0, 0.26), (0.14, 0.12, 0.03), 0.010)),
             ("perchoir", BOIS_FONCE, capsule((0, 0.13, 0.10), 0.008, 0.040, axe="y"))]
    return parts, 0.008, ((-0.14, -0.12, 0), (0.14, 0.17, 0.29))


def mangeoire_a_oiseaux(p):
    parts = [("poteau", BOIS_FONCE, cylindre((0, 0, 0.45), 0.030, 0.45, 0.008)),
             ("plateau", BOIS, boite((0, 0, 0.89), (0.25, 0.20, 0.020), 0.008))]
    for s in (-1, 1):
        parts.append(("montant", BOIS_FONCE, boite((s * 0.20, 0, 1.01), (0.020, 0.020, 0.11), 0.005)))
    parts.append(("toit", BOIS_FONCE, boite((0, 0, 1.15), (0.28, 0.22, 0.03), 0.010)))
    return parts, 0.010, ((-0.28, -0.22, 0), (0.28, 0.22, 1.18))


def fontaine(p):
    parts = [("bassin", METAL, cylindre((0, 0, 0.08), 0.25, 0.08, 0.012)),
             ("colonne", METAL, cylindre((0, 0, 0.40), 0.05, 0.32, 0.010)),
             ("vasque", METAL, cylindre((0, 0, 0.72), 0.15, 0.04, 0.010))]
    return parts, 0.012, ((-0.25, -0.25, 0), (0.25, 0.25, 0.76))


def treillis(p):
    parts = [("cadre", BOIS_FONCE, boite((s * 0.25, 0, 0.45), (0.02, 0.02, 0.45), 0.005)) for s in (-1, 1)]
    parts.append(("cadre", BOIS_FONCE, boite((0, 0, 0.90), (0.27, 0.02, 0.02), 0.005)))
    parts.append(("cadre", BOIS_FONCE, boite((0, 0, 0.02), (0.27, 0.02, 0.02), 0.005)))
    for i in range(4):
        parts.append(("lame", BOIS, boite((0, 0, 0.15 + 0.20 * i), (0.24, 0.010, 0.010), 0.004)))
    return parts, 0.006, ((-0.27, -0.02, 0), (0.27, 0.02, 0.92))


def pergola(p):
    parts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("poteau", BOIS_FONCE, boite((sx * 0.55, sy * 0.35, 1.10), (0.04, 0.04, 1.10), 0.008)))
    for sy in (-1, 1):
        parts.append(("poutre", BOIS, boite((0, sy * 0.35, 2.20), (0.60, 0.04, 0.05), 0.008)))
    for x in np.linspace(-0.50, 0.50, 5):
        parts.append(("lame", BOIS, boite((x, 0, 2.28), (0.03, 0.38, 0.03), 0.006)))
    return parts, 0.010, ((-0.59, -0.39, 0), (0.59, 0.39, 2.31))


# --- Salle de bain (10) ------------------------------------------------------
def colonne_de_douche(p):
    parts = [("colonne", METAL, boite((0, 0, 1.00), (0.030, 0.030, 1.00), 0.008)),
             ("pommeau", METAL, cylindre((0, 0, 1.90), 0.12, 0.015, 0.010)),
             ("bras", METAL, capsule((0, 0, 1.80), 0.015, 0.10, axe="y"))]
    return parts, 0.010, ((-0.12, -0.12, 0), (0.12, 0.12, 1.915))


def paroi_de_douche(p):
    parts = [("paroi", (0.70, 0.85, 0.90), boite((0, 0, 0.95), (0.020, 0.45, 0.95), 0.010)),
             ("montant", METAL, boite((0, 0.45, 0.95), (0.030, 0.030, 0.95), 0.008))]
    return parts, 0.010, ((-0.03, -0.48, 0), (0.03, 0.48, 1.90))


def armoire_de_toilette(p):
    return _caisson(p, 1.60, 0.60, 0.35, portes=2)


def etagere_de_salle_de_bain(p):
    return _etagere_dim(p, 0.80, 0.60, 0.20, 3)


def distributeur_de_savon(p):
    parts = [("flacon", (0.70, 0.85, 0.90), revolution((0, 0, 0), [(0, 0.040), (0.02, 0.050), (0.12, 0.050)])),
             ("pompe", METAL, cylindre((0, 0, 0.130), 0.015, 0.020)),
             ("bec", METAL, capsule((0.03, 0, 0.155), 0.010, 0.030, axe="x"))]
    return parts, 0.006, ((-0.05, -0.05, 0), (0.07, 0.05, 0.17))


def gobelet_a_dents(p):
    return [("gobelet", (0.70, 0.85, 0.90),
             revolution((0, 0, 0), [(0, 0.035), (0.02, 0.045), (0.10, 0.045)]))], 0.005, \
        ((-0.045, -0.045, 0), (0.045, 0.045, 0.10))


def brosse_a_cheveux(p):
    parts = [("manche", BOIS_FONCE, capsule((-0.06, 0, 0.015), 0.015, 0.080, axe="x")),
             ("tete", BOIS_FONCE, boite((0.06, 0, 0.015), (0.06, 0.03, 0.015), 0.010)),
             ("soies", NOIR, boite((0.06, 0, 0.035), (0.05, 0.025, 0.010), 0.004))]
    return parts, 0.005, ((-0.14, -0.03, 0), (0.12, 0.03, 0.045))


def seche_cheveux(p):
    parts = [("corps", NOIR, cylindre((0, 0, 0.10), 0.050, 0.10, 0.015)),
             ("poignee", NOIR, capsule((0, 0, 0.030), 0.035, 0.030)),
             ("bec", NOIR, cylindre((0, 0, 0.210), 0.030, 0.020, 0.008))]
    return parts, 0.010, ((-0.05, -0.05, 0), (0.05, 0.05, 0.23))


def tabouret_de_bain(p):
    return _siege_dim(p, 0.40, 0.40, 0.40, dossier_h=0)


def rideau_de_douche(p):
    parts = [("tringle", METAL, cylindre((0, 0, 1.90), 0.015, 0.45, axe="x")),
             ("rideau", (0.70, 0.85, 0.90), boite((0, 0, 0.95), (0.40, 0.050, 0.95), 0.008))]
    return parts, 0.008, ((-0.45, -0.05, 0), (0.45, 0.05, 1.915))


# --- Sacs et accessoires (13) -----------------------------------------------
def besace(p):
    return _sac_dim(p, 0.30, 0.25, 0.10)


def sacoche(p):
    return _sac_dim(p, 0.35, 0.28, 0.12)


def sac_banane(p):
    parts = [("sac", NOIR, boite((0, 0, 0.060), (0.18, 0.05, 0.060), 0.050)),
             ("sangle", NOIR, capsule((0, 0.045, 0.115), 0.012, 0.18, axe="x"))]
    return parts, 0.010, ((-0.18, -0.06, 0), (0.18, 0.08, 0.16))


def cabas(p):
    return _sac_dim(p, 0.30, 0.32, 0.18)


def panier(p):
    parts = [("panier", BOIS, revolution((0, 0, 0), [(0, 0.10), (0.02, 0.14), (0.20, 0.16)])),
             ("anse", BOIS_FONCE, tore((0, 0, 0.20), 0.10, 0.012, axe="y"))]
    return parts, 0.008, ((-0.16, -0.16, 0), (0.16, 0.16, 0.31))


def pochette(p):
    parts = [("pochette", NOIR, boite((0, 0, 0.050), (0.12, 0.03, 0.050), 0.020)),
             ("bandouliere", NOIR, capsule((0, 0, 0.100), 0.008, 0.10, axe="x"))]
    return parts, 0.008, ((-0.12, -0.03, 0), (0.12, 0.03, 0.13))


def etui_a_lunettes(p):
    return [("etui", BOIS_FONCE, boite((0, 0, 0.020), (0.09, 0.035, 0.020), 0.018))], 0.006, \
        ((-0.09, -0.035, 0), (0.09, 0.035, 0.04))


def porte_cles(p):
    parts = [("anneau", METAL, tore((0, 0, 0.031), 0.025, 0.006, axe="z")),
             ("porte-cle", METAL, boite((0.06, 0, 0.025), (0.04, 0.010, 0.012), 0.004))]
    return parts, 0.004, ((-0.031, -0.031, 0), (0.10, 0.031, 0.05))


def cravate(p):
    parts = [("noeud", MARINE, boite((0, 0, 0.020), (0.03, 0.02, 0.02), 0.010)),
             ("lame", MARINE, boite((0, 0, 0.20), (0.05, 0.010, 0.18), 0.010))]
    return parts, 0.008, ((-0.05, -0.02, 0), (0.05, 0.02, 0.38))


def noeud_papillon(p):
    parts = [("noeud", NOIR, boite((0, 0, 0.030), (0.02, 0.02, 0.03), 0.008)),
             ("aile", NOIR, boite((-0.05, 0, 0.030), (0.04, 0.015, 0.025), 0.010)),
             ("aile", NOIR, boite((0.05, 0, 0.030), (0.04, 0.015, 0.025), 0.010))]
    return parts, 0.006, ((-0.09, -0.02, 0), (0.09, 0.02, 0.06))


def foulard(p):
    return [("foulard", TISSU, boite((0, 0, 0.015), (0.25, 0.06, 0.015), 0.010))], 0.006, \
        ((-0.25, -0.06, 0), (0.25, 0.06, 0.03))


def echarpe(p):
    parts = [("echarpe", TISSU, boite((0, 0, 0.015), (0.30, 0.08, 0.015), 0.010))]
    for x in (-0.28, 0.28):
        parts.append(("franges", TISSU, capsule((x, 0, 0.015), 0.010, 0.040, axe="x")))
    return parts, 0.006, ((-0.33, -0.08, 0), (0.33, 0.08, 0.03))


def gants(p):
    parts = [("lien", NOIR, capsule((0, 0, 0.060), 0.010, 0.08, axe="x"))]
    for s in (-1, 1):
        parts.append(("gant", NOIR, boite((s * 0.08, 0, 0.060), (0.05, 0.03, 0.060), 0.025)))
        parts.append(("pouce", NOIR, capsule((s * 0.08 + 0.05, 0, 0.040), 0.018, 0.030)))
    return parts, 0.008, ((-0.14, -0.03, 0), (0.14, 0.03, 0.12))


# --- Chaussures et textile (10) ---------------------------------------------
def sandale(p):
    return _chaussure_dim(p, 0.30, 0.12, 0.06, TERRE)


def tong(p):
    return _chaussure_dim(p, 0.28, 0.11, 0.05, (0.20, 0.45, 0.65))


def mocassin(p):
    return _chaussure_dim(p, 0.32, 0.13, 0.09, BOIS_FONCE)


def escarpin(p):
    parts, k, (lo, hi) = _chaussure_dim(p, 0.28, 0.10, 0.10, NOIR)
    parts.append(("talon", NOIR, cylindre((-0.10, 0, 0.030), 0.015, 0.030, 0.005)))
    return parts, k, (lo, hi)


def bottine(p):
    return _chaussure_dim(p, 0.30, 0.12, 0.22, BOIS_FONCE)


def chausson(p):
    return _chaussure_dim(p, 0.26, 0.13, 0.07, TISSU)


def chaussette(p):
    parts = [("jambe", TISSU, cylindre((0, 0, 0.12), 0.05, 0.10, 0.010)),
             ("pied", TISSU, boite((0, 0.08, 0.03), (0.05, 0.10, 0.03), 0.020))]
    return parts, 0.008, ((-0.05, -0.05, 0), (0.05, 0.18, 0.22))


def pyjama(p):
    parts = [("haut", TISSU, boite((0, 0, 0.050), (0.20, 0.15, 0.050), 0.020)),
             ("pantalon", TISSU, boite((0, 0, 0.020), (0.18, 0.13, 0.020), 0.015))]
    return parts, 0.010, ((-0.20, -0.15, 0), (0.20, 0.15, 0.10))


def chemise(p):
    parts = [("chemise", BLANC, boite((0, 0, 0.040), (0.20, 0.15, 0.040), 0.020)),
             ("col", BLANC, boite((0, 0.15, 0.070), (0.06, 0.03, 0.030), 0.010))]
    return parts, 0.010, ((-0.20, -0.15, 0), (0.20, 0.18, 0.10))


def robe(p):
    parts = [("jupe", TISSU, revolution((0, 0, 0), [(0, 0.20), (0.02, 0.18), (0.20, 0.10)])),
             ("bustier", TISSU, boite((0, 0, 0.28), (0.10, 0.06, 0.10), 0.030))]
    return parts, 0.012, ((-0.20, -0.20, 0), (0.20, 0.20, 0.40))


# --- Jouets (18) -------------------------------------------------------------
def poupee(p):
    parts = [("corps", (0.90, 0.65, 0.55), boite((0, 0, 0.12), (0.05, 0.03, 0.08), 0.020)),
             ("tete", (0.95, 0.75, 0.65), sphere((0, 0, 0.24), 0.05))]
    for s in (-1, 1):
        parts.append(("bras", (0.90, 0.65, 0.55), capsule((s * 0.06, 0, 0.14), 0.015, 0.04)))
        parts.append(("jambe", (0.90, 0.65, 0.55), capsule((s * 0.03, 0, 0.03), 0.015, 0.03)))
    return parts, 0.010, ((-0.08, -0.04, 0), (0.08, 0.04, 0.30))


def figurine(p):
    parts = [("socle", NOIR, cylindre((0, 0, 0.010), 0.05, 0.010, 0.004)),
             ("corps", ORANGE, boite((0, 0, 0.07), (0.03, 0.02, 0.05), 0.010)),
             ("tete", (0.95, 0.75, 0.65), sphere((0, 0, 0.14), 0.03))]
    return parts, 0.006, ((-0.05, -0.05, 0), (0.05, 0.05, 0.17))


def cerf_volant(p):
    parts = [("corps", ORANGE, boite((0, 0, 0.08), (0.04, 0.03, 0.08), 0.020)),
             ("aile", ORANGE, boite((-0.08, 0, 0.14), (0.05, 0.02, 0.02), 0.010)),
             ("aile", ORANGE, boite((0.08, 0, 0.14), (0.05, 0.02, 0.02), 0.010)),
             ("ficelle", NOIR, capsule((0, 0, 0.22), 0.004, 0.06))]
    return parts, 0.006, ((-0.13, -0.03, 0), (0.13, 0.03, 0.28))


def ballon_de_basket(p):
    parts = [("ballon", ORANGE, sphere((0, 0, 0.12), 0.12)),
             ("ligne", NOIR, tore((0, 0, 0.12), 0.115, 0.006, axe="z"))]
    return parts, 0.008, ((-0.12, -0.12, 0), (0.12, 0.12, 0.24))


def raquette(p):
    parts = [("manche", NOIR, capsule((0, 0, 0.10), 0.015, 0.11)),
             ("tete", METAL, tore((0, 0, 0.30), 0.10, 0.012, axe="y")),
             ("tamis", (0.90, 0.90, 0.85), cylindre((0, 0, 0.30), 0.09, 0.005, 0.002, axe="y"))]
    return parts, 0.008, ((-0.10, -0.03, 0), (0.10, 0.03, 0.41))


def club_de_golf(p):
    parts = [("manche", METAL, capsule((0, 0, 0.40), 0.008, 0.40)),
             ("tete", METAL, boite((0.04, 0, 0.020), (0.04, 0.02, 0.02), 0.008))]
    return parts, 0.005, ((-0.02, -0.02, 0), (0.08, 0.02, 0.80))


def batte_de_baseball(p):
    parts = [("manche", BOIS, capsule((0, 0, 0.15), 0.015, 0.15)),
             ("barrel", BOIS, capsule((0, 0, 0.45), 0.030, 0.20))]
    return parts, 0.008, ((-0.03, -0.03, 0), (0.03, 0.03, 0.65))


def jeu_de_dames(p):
    parts = [("plateau", BOIS, boite((0, 0, 0.010), (0.20, 0.20, 0.010), 0.005))]
    for x, y in ((-0.10, -0.10), (0, 0), (0.10, 0.10), (-0.10, 0.10), (0.10, -0.10)):
        parts.append(("pion", NOIR, cylindre((x, y, 0.030), 0.025, 0.010, 0.005)))
    return parts, 0.005, ((-0.20, -0.20, 0), (0.20, 0.20, 0.04))


def jeu_d_echecs(p):
    parts = [("plateau", BOIS, boite((0, 0, 0.010), (0.20, 0.20, 0.010), 0.005))]
    for x, y in ((-0.10, -0.10), (0, 0), (0.10, 0.10), (-0.10, 0.10)):
        parts.append(("piece", BLANC, cylindre((x, y, 0.035), 0.020, 0.015, 0.005)))
    return parts, 0.005, ((-0.20, -0.20, 0), (0.20, 0.20, 0.05))


def cartes_a_jouer(p):
    return [("paquet", BLANC, boite((0, 0, 0.020), (0.06, 0.09, 0.020), 0.006))], 0.004, \
        ((-0.06, -0.09, 0), (0.06, 0.09, 0.04))


def yoyo(p):
    parts = [("disque", ORANGE, cylindre((0, 0, 0.015), 0.06, 0.015, 0.005)),
             ("disque", ORANGE, cylindre((0, 0, 0.050), 0.06, 0.015, 0.005)),
             ("axe", METAL, cylindre((0, 0, 0.040), 0.008, 0.020, 0.003)),
             ("ficelle", NOIR, capsule((0, 0, 0.110), 0.004, 0.050))]
    return parts, 0.006, ((-0.06, -0.06, 0), (0.06, 0.06, 0.17))


def cerceau(p):
    return [("cerceau", (0.20, 0.55, 0.80), tore((0, 0, 0.30), 0.30, 0.02, axe="y"))], 0.008, \
        ((-0.30, -0.02, 0), (0.30, 0.02, 0.60))


def corde_a_sauter(p):
    parts = [("corde", NOIR, tore((0, 0, 0.25), 0.25, 0.008, axe="y"))]
    for s in (-1, 1):
        parts.append(("poignee", BOIS, capsule((s * 0.25, 0, 0.25), 0.015, 0.050)))
    return parts, 0.006, ((-0.27, -0.02, 0), (0.27, 0.02, 0.50))


def skateboard(p):
    parts = [("planche", BOIS, boite((0, 0, 0.060), (0.30, 0.08, 0.010), 0.008))]
    for x in (-0.20, 0.20):
        parts.append(("truck", METAL, boite((x, 0, 0.035), (0.04, 0.06, 0.015), 0.006)))
        for sy in (-1, 1):
            parts.append(("roue", NOIR, cylindre((x, sy * 0.07, 0.020), 0.020, 0.012, 0.005, axe="y")))
    return parts, 0.008, ((-0.30, -0.09, 0), (0.30, 0.09, 0.07))


def camion_de_pompier(p):
    parts, k, (lo, hi) = _vehicule_dim(p, 2.2, 0.9, 1.2, (0.85, 0.15, 0.12))
    h = 1.2 * p.get("hauteur", 1.0)
    parts.append(("echelle", METAL, boite((0, 0, h), (0.60, 0.10, 0.03), 0.008)))
    return parts, k, ((-1.10, -0.47, 0), (1.10, 0.47, h + 0.03))


def grue_jouet(p):
    parts = [("base", (0.95, 0.75, 0.15), boite((0, 0, 0.08), (0.20, 0.12, 0.08), 0.015)),
             ("cabine", (0.95, 0.75, 0.15), boite((-0.05, 0, 0.22), (0.08, 0.08, 0.10), 0.015)),
             ("fleche", METAL, boite((0.20, 0, 0.32), (0.30, 0.03, 0.03), 0.008)),
             ("cable", NOIR, capsule((0.45, 0, 0.22), 0.004, 0.10))]
    return parts, 0.010, ((-0.25, -0.12, 0), (0.50, 0.12, 0.34))


def tracteur_jouet(p):
    return _vehicule_dim(p, 1.6, 0.8, 1.0, (0.20, 0.55, 0.25))


def pelleteuse_jouet(p):
    parts = [("base", (0.95, 0.75, 0.15), boite((0, 0, 0.10), (0.20, 0.12, 0.10), 0.015)),
             ("cabine", (0.95, 0.75, 0.15), boite((-0.08, 0, 0.25), (0.08, 0.08, 0.10), 0.015)),
             ("bras", METAL, boite((0.15, 0, 0.20), (0.15, 0.03, 0.03), 0.008)),
             ("godet", METAL, boite((0.32, 0, 0.15), (0.08, 0.10, 0.05), 0.015))]
    return parts, 0.010, ((-0.28, -0.12, 0), (0.40, 0.12, 0.35))


# --- Véhicules (10) ----------------------------------------------------------
def moto(p):
    parts = [("roue", NOIR, tore((-0.45, 0, 0.205), 0.18, 0.025, axe="y")),
             ("roue", NOIR, tore((0.45, 0, 0.205), 0.18, 0.025, axe="y")),
             ("cadre", METAL, capsule((0, 0, 0.30), 0.030, 0.35, axe="x")),
             ("selle", NOIR, boite((-0.10, 0, 0.35), (0.12, 0.06, 0.03), 0.015)),
             ("guidon", METAL, capsule((0.35, 0, 0.55), 0.015, 0.10, axe="y")),
             ("fourche", METAL, capsule((0.38, 0, 0.40), 0.015, 0.16))]
    return parts, 0.012, ((-0.63, -0.10, 0), (0.63, 0.10, 0.62))


def scooter(p):
    parts = [("plateau", METAL, boite((0, 0, 0.10), (0.30, 0.08, 0.03), 0.008)),
             ("roue", NOIR, cylindre((-0.30, 0, 0.08), 0.08, 0.02, 0.006, axe="y")),
             ("roue", NOIR, cylindre((0.30, 0, 0.08), 0.08, 0.02, 0.006, axe="y")),
             ("colonne", METAL, capsule((0.30, 0, 0.40), 0.015, 0.30)),
             ("guidon", METAL, capsule((0.30, 0, 0.70), 0.012, 0.12, axe="y")),
             ("selle", NOIR, boite((-0.10, 0, 0.35), (0.15, 0.06, 0.03), 0.015)),
             ("tige de selle", METAL, capsule((-0.10, 0, 0.22), 0.015, 0.10))]
    return parts, 0.010, ((-0.38, -0.12, 0), (0.42, 0.12, 0.72))


def quad(p):
    return _vehicule_dim(p, 1.6, 0.9, 1.0, (0.80, 0.20, 0.15))


def tracteur(p):
    parts = [("corps", VERT, boite((0, 0, 0.45), (0.35, 0.20, 0.20), 0.020)),
             ("cabine", VERT, boite((-0.10, 0, 0.78), (0.18, 0.18, 0.16), 0.020))]
    for sx in (-0.30, 0.30):
        for sy in (-1, 1):
            r = 0.22 if sx < 0 else 0.14
            parts.append(("roue", NOIR, cylindre((sx, sy * 0.22, r), r, 0.05, 0.010, axe="y")))
    return parts, 0.012, ((-0.52, -0.27, 0), (0.52, 0.27, 0.95))


def pelleteuse(p):
    parts = [("base", (0.95, 0.75, 0.15), boite((0, 0, 0.20), (0.40, 0.25, 0.20), 0.020)),
             ("cabine", (0.95, 0.75, 0.15), boite((-0.10, 0, 0.55), (0.18, 0.18, 0.18), 0.020)),
             ("bras", METAL, boite((0.35, 0, 0.42), (0.30, 0.05, 0.05), 0.010)),
             ("godet", METAL, boite((0.65, 0, 0.32), (0.15, 0.20, 0.10), 0.020))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("roue", NOIR, cylindre((sx * 0.30, sy * 0.26, 0.10), 0.10, 0.04, 0.008, axe="y")))
    return parts, 0.012, ((-0.80, -0.30, 0), (0.80, 0.30, 0.73))


def grue(p):
    parts = [("base", NOIR, boite((0, 0, 0.10), (0.30, 0.25, 0.10), 0.015)),
             ("tour", (0.95, 0.75, 0.15), boite((0, 0, 0.80), (0.08, 0.08, 0.70), 0.010)),
             ("fleche", (0.95, 0.75, 0.15), boite((0.40, 0, 1.50), (0.50, 0.04, 0.04), 0.008)),
             ("contrepoids", NOIR, boite((-0.20, 0, 1.50), (0.10, 0.06, 0.06), 0.010)),
             ("cable", NOIR, capsule((0.75, 0, 1.32), 0.005, 0.20))]
    return parts, 0.012, ((-0.30, -0.25, 0), (0.90, 0.25, 1.55))


def ambulance(p):
    parts, k, (lo, hi) = _vehicule_dim(p, 2.2, 0.9, 1.2, BLANC)
    w = 0.9 * p.get("largeur", 1.0)
    parts.append(("croix", (0.85, 0.15, 0.12), boite((0.30, w / 2, 0.70), (0.10, 0.012, 0.03), 0.004)))
    parts.append(("croix", (0.85, 0.15, 0.12), boite((0.30, w / 2, 0.70), (0.03, 0.012, 0.10), 0.004)))
    return parts, k, ((-1.10, -0.47, 0), (1.10, 0.47, 1.20))


def benne(p):
    parts, k, (lo, hi) = _vehicule_dim(p, 2.2, 0.9, 1.2, (0.95, 0.75, 0.15))
    parts.append(("benne", METAL, boite((-0.30, 0, 0.85), (0.55, 0.42, 0.25), 0.020)))
    return parts, k, ((-1.10, -0.47, 0), (1.10, 0.47, 1.20))


def taxi(p):
    parts, k, (lo, hi) = _vehicule_dim(p, 1.9, 0.8, 0.9, (0.95, 0.75, 0.15))
    h = 0.9 * p.get("hauteur", 1.0)
    parts.append(("enseigne", BLANC, boite((-0.05, 0, h), (0.10, 0.04, 0.04), 0.010)))
    return parts, k, ((-0.95, -0.42, 0), (0.95, 0.42, h + 0.04))


def fourgon(p):
    parts, k, (lo, hi) = _vehicule_dim(p, 2.4, 1.0, 1.5, BLANC)
    parts.append(("cargaison", BLANC, boite((-0.40, 0, 1.05), (0.75, 0.48, 0.40), 0.020)))
    return parts, k, ((-1.20, -0.52, 0), (1.20, 0.52, 1.50))


# --- Deux objets détaillés : gobelet jetable et fourreau de téléphone -------------------------
CUIR = (0.30, 0.18, 0.10)
CUIR_FONCE = (0.18, 0.10, 0.06)
FIL = (0.82, 0.74, 0.58)


def _manchon_conique(z0, z1, r0, r1, ep):
    """Manchon mince autour d'un cône, ouvert aux deux bouts (bords arrondis)."""
    z0, z1 = float(z0), float(z1)

    def f(X, Y, Z):
        t = np.clip((Z - z0) / (z1 - z0), 0.0, 1.0)
        rayon = r0 + (r1 - r0) * t
        dz = np.maximum(np.maximum(z0 - Z, Z - z1), 0.0)
        return np.sqrt((np.hypot(X, Y) - rayon) ** 2 + dz ** 2) - ep / 2
    return f


def gobelet_jetable(p):
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    mur = max(0.0045, 0.0028 * lf)
    fond = max(0.006, 0.006 * hf)
    profil = [(0.000 * hf, 0.0300 * lf), (0.008 * hf, 0.0305 * lf),
              (0.055 * hf, 0.0365 * lf), (0.100 * hf, 0.0430 * lf),
              (0.110 * hf, 0.0435 * lf)]
    haut = 0.110 * hf
    tube = 0.0035 * max(lf, 0.9)
    parts = [("corps", BLANC, revolution((0, 0, 0), profil, mur=mur, fond=fond)),
             ("bord roulé", BLANC, tore((0, 0, haut), 0.0435 * lf, tube)),
             ("bord inférieur", (0.78, 0.78, 0.76), tore((0, 0, 0.003 * hf), 0.0300 * lf, 0.0025 * max(lf, 0.9)))]
    z0, z1 = 0.045 * hf, 0.080 * hf
    r0 = (0.0348 + 0.002) * lf
    r1 = (0.0396 + 0.002) * lf
    parts.append(("manchon", TERRE, _manchon_conique(z0, z1, r0, r1, 0.006 * lf)))
    parts.append(("filet", MARINE, tore((0, 0, 0.091 * hf), 0.0410 * lf, 0.0018 * max(lf, 0.9))))
    return parts, 0.004, ((-0.047 * max(lf, 0.9), -0.047 * max(lf, 0.9), 0),
                          (0.047 * max(lf, 0.9), 0.047 * max(lf, 0.9), haut + tube))


def fourreau_de_telephone(p):
    lf, hf = p.get("largeur", 1.0), p.get("hauteur", 1.0)
    w = 0.042 * lf
    h = 0.150 * hf
    parts = [("fond", CUIR_FONCE, boite((0, 0.004, 0.005 * hf), (w, 0.014, 0.005 * hf), 0.006)),
             ("dos", CUIR, boite((0, 0.010, h / 2), (w, 0.0035, h / 2), 0.007)),
             ("avant", CUIR, boite((0, -0.010, 0.47 * h), (w, 0.0035, 0.47 * h), 0.007)),
             ("côté", CUIR_FONCE, boite((-w + 0.004, 0, h / 2), (0.004, 0.007, h / 2), 0.003)),
             ("côté", CUIR_FONCE, boite((w - 0.004, 0, h / 2), (0.004, 0.007, h / 2), 0.003)),
             ("rabat", CUIR, boite((0, -0.018, 0.853 * h), (w, 0.0035, 0.217 * h), 0.008)),
             ("bouton", METAL, cylindre((0, -0.022, 0.787 * h), 0.005 * max(lf, 0.9), 0.0018, 0.0006, axe="y")),
             ("surpiqûre", FIL, boite((-w + 0.008, -0.0132, 0.50 * h), (0.0014, 0.0012, 0.333 * h), 0.0006)),
             ("surpiqûre", FIL, boite((w - 0.008, -0.0132, 0.50 * h), (0.0014, 0.0012, 0.333 * h), 0.0006)),
             ("surpiqûre", FIL, boite((0, -0.0215, 0.641 * h), (w - 0.006, 0.0010, 0.0014), 0.0006))]
    for zc, hz in ((0.920, 0.027), (0.480, 0.027)):
        parts.append(("passant", CUIR_FONCE, boite((0, 0.020, zc * h), (0.020 * lf, 0.010, hz * h), 0.003)))
    parts.append(("passant", CUIR_FONCE, boite((0, 0.030, 0.700 * h), (0.020 * lf, 0.0035, 0.233 * h), 0.004)))
    return parts, 0.005, ((-w - 0.004, -0.025, 0), (w + 0.004, 0.034, 1.10 * h))


# --- Coque de téléphone Android, détaillée ---------------------------------------------------
CUIVRE = (0.72, 0.38, 0.15)
CUIVRE_FONCE = (0.52, 0.24, 0.08)


def _prisme_arrondi(cx, cy, z0, z1, demi_x, demi_y, r_xy, r_z):
    """Prisme à coins arrondis dans le plan (r_xy) et arêtes adoucies (r_z)."""
    cz, hz = (z0 + z1) / 2, (z1 - z0) / 2
    r_xy, r_z = min(r_xy, demi_x, demi_y), min(r_z, hz)

    def f(X, Y, Z):
        qx = np.abs(X - cx) - (demi_x - r_xy)
        qy = np.abs(Y - cy) - (demi_y - r_xy)
        qz = np.abs(Z - cz) - (hz - r_z)
        d2 = (np.minimum(np.maximum(qx, qy), 0.0)
              + np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - (r_xy - r_z))
        return (np.minimum(np.maximum(d2, qz), 0.0)
                + np.hypot(np.maximum(d2, 0), np.maximum(qz, 0)) - r_z)
    return f


def _coque_creuse(demi_x, demi_y, z0, z1, ep, tb, r_out, r_in):
    """Coque ouverte : fond plein en haut, parois sur le pourtour, cavité ouverte vers le bas."""
    outer = _prisme_arrondi(0, 0, z0, z1, demi_x, demi_y, r_out, 0.0015)
    ibot, itop = z0 - 0.02, z1 - tb
    inner = _prisme_arrondi(0, 0, ibot, itop, demi_x - ep, demi_y - ep, r_in, 0.0015)

    def f(X, Y, Z):
        return np.maximum(outer(X, Y, Z), -inner(X, Y, Z))
    return f


def coque_android(p):
    lf, hf = p.get("largeur", 1.0), p.get("hauteur", 1.0)
    s = min(lf, hf)
    W, H = 0.078 * lf, 0.160 * hf
    ep, tb, z1 = 0.0045, 0.0040, 0.010
    parts = [("coque", CUIVRE, _coque_creuse(W / 2, H / 2, 0.0, z1, ep, tb, 0.009, 0.007))]
    # Boutons latéraux.
    for x, y, hy in ((W / 2, 0.028 * hf, 0.006 * hf), (W / 2, 0.008 * hf, 0.006 * hf),
                     (-W / 2, 0.020 * hf, 0.010 * hf)):
        parts.append(("bouton", CUIVRE, boite((x, y, 0.005), (0.0015, hy, 0.0025), 0.0012)))
    # Connecteur et haut-parleurs en bas, micro en haut.
    parts.append(("port", NOIR, boite((0, -H / 2, 0.0035), (0.007, 0.0015, 0.002), 0.0008)))
    for x in (-0.013, 0.013):
        parts.append(("haut-parleur", NOIR, cylindre((x, -H / 2, 0.0035), 0.0016, 0.0016, 0.0005, axe="y")))
    parts.append(("micro", NOIR, cylindre((0, H / 2, 0.004), 0.0015, 0.0012, 0.0004, axe="y")))
    # Coins renforcés.
    for sx in (-1, 1):
        parts.append(("coin", METAL, boite((sx * (W / 2 - 0.003), -H / 2 + 0.003, 0.0025),
                                           (0.0025, 0.0025, 0.002), 0.0015)))
    # Îlot photo sur le dos.
    ix, iy = -0.010 * lf, 0.048 * hf
    iz0, iz1 = z1 - 0.001, z1 + 0.0038
    parts.append(("îlot photo", CUIVRE, _prisme_arrondi(ix, iy, iz0, iz1,
                                                       0.029 * lf, 0.022 * hf, 0.006 * s, 0.0015)))
    parts.append(("plaque", CUIVRE_FONCE, boite((ix, iy, iz1 - 0.0002),
                                                (0.027 * lf, 0.020 * hf, 0.0007), 0.0005)))
    lentilles = [(-0.015, 0.008), (-0.015, -0.008), (0.004, 0.0)]
    for dx, dy in lentilles:
        cx, cy = ix + dx * lf, iy + dy * hf
        parts.append(("objectif", NOIR, cylindre((cx, cy, iz1 + 0.0005), 0.0063 * s, 0.0012, 0.0004)))
        parts.append(("bague", METAL, tore((cx, cy, iz1 + 0.0005), 0.0083 * s, 0.0020 * s)))
    for dx, dy, r in ((0.017, 0.009, 0.0032), (0.017, -0.007, 0.0023)):
        cx, cy = ix + dx * lf, iy + dy * hf
        parts.append(("flash", NOIR, cylindre((cx, cy, iz1 + 0.0002), r * s, 0.0010, 0.0003)))
        parts.append(("bague", METAL, tore((cx, cy, iz1 + 0.0002), (r + 0.0018) * s, 0.0012 * s)))
    return parts, 0.003, ((-W / 2 - 0.002, -H / 2 - 0.002, 0), (W / 2 + 0.002, H / 2 + 0.002, 0.018))


# --- Gobelets : voyage isotherme, carton imprimé et carton blanc 12 oz -----------------------
TAN = (0.80, 0.58, 0.38)
CAFE = (0.33, 0.19, 0.11)
CREME = (0.95, 0.90, 0.80)
ANTHRACITE = (0.13, 0.14, 0.16)
GRIS = (0.28, 0.29, 0.31)


def _gobelet_papier(p, couleur, decor=False):
    """Gobelet en carton conique, bord roulé, fond plein ; décor en relief si demandé."""
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    haut = 0.1022 * hf
    r_bas, r_haut = 0.028 * lf, 0.0432 * lf
    mur = max(0.0050, 0.0030 * lf)
    fond = max(0.006, 0.005 * hf)
    profil = [(0.0, r_bas), (0.004 * hf, r_bas + 0.0002),
              (0.098 * hf, r_haut - 0.0002), (haut, r_haut)]
    parts = [("corps", couleur, revolution((0, 0, 0), profil, mur=mur, fond=fond)),
             ("bord roulé", BLANC, tore((0, 0, haut), r_haut, 0.0024 * max(lf, 0.95))),
             ("pied", (0.80, 0.80, 0.78), tore((0, 0, 0.0026 * hf), r_bas, 0.0018 * max(lf, 0.9)))]

    def rayon(z):
        t = np.clip(z / haut, 0.0, 1.0)
        return r_bas + (r_haut - r_bas) * t

    if decor:
        z0, z1 = 0.010 * hf, 0.052 * hf
        parts.append(("impression basse", CAFE, _manchon_conique(
            z0, z1, rayon(z0) + 0.0002, rayon(z1) + 0.0002, 0.005 * max(lf, 1.0))))
        z2, z3 = 0.083 * hf, 0.087 * hf
        parts.append(("filet", CAFE, _manchon_conique(
            z2, z3, rayon(z2) + 0.0002, rayon(z3) + 0.0002, 0.005 * max(lf, 1.0))))
        zl = 0.066 * hf
        rl = rayon(zl)
        parts.append(("pastille", CAFE, cylindre((0, -rl, zl), 0.014 * lf, 0.0022, 0.0008, axe="y")))
        parts.append(("médaillon", CREME, cylindre((0, -rl - 0.0018, zl), 0.0095 * lf, 0.0010, 0.0005, axe="y")))
        parts.append(("graine", CAFE, capsule((0, -rl - 0.0027, zl), 0.0022 * lf, 0.004 * lf, axe="x")))
    else:
        z = 0.096 * hf
        parts.append(("filet", (0.84, 0.84, 0.82), tore((0, 0, z), rayon(z), 0.0012 * max(lf, 0.9))))
    return parts, 0.0025, ((-r_haut - 0.002, -r_haut - 0.002, 0),
                           (r_haut + 0.002, r_haut + 0.002, haut + 0.002))


def gobelet_en_carton(p):
    return _gobelet_papier(p, TAN, decor=True)


def gobelet_carton_blanc(p):
    return _gobelet_papier(p, BLANC, decor=False)


def gobelet_de_voyage(p):
    """Gobelet isotherme à couvercle vissé, buse de dégustation et logo en relief."""
    hf, lf = p.get("hauteur", 1.0), p.get("largeur", 1.0)
    haut = 0.168 * hf
    r_bas, r_haut = 0.031 * lf, 0.0415 * lf
    profil = [(0.0, r_bas), (0.004 * hf, r_bas + 0.0002), (0.012 * hf, r_bas + 0.0006),
              (0.160 * hf, r_haut - 0.0005), (haut, r_haut)]
    parts = [("corps", ANTHRACITE, revolution((0, 0, 0), profil)),
             ("pied", GRIS, tore((0, 0, 0.0024 * hf), r_bas * 0.99, 0.0016 * max(lf, 0.9)))]

    def rayon(z):
        t = np.clip(z / haut, 0.0, 1.0)
        return r_bas + (r_haut - r_bas) * t

    z0, z1 = 0.050 * hf, 0.104 * hf
    parts.append(("grip", GRIS, _manchon_conique(
        z0, z1, rayon(z0) + 0.0005, rayon(z1) + 0.0005, 0.005 * max(lf, 0.9))))
    # Couvercle : jupe, plateau, joint et languette.
    parts.append(("couvercle", ANTHRACITE, cylindre((0, 0, 0.174 * hf), 0.0435 * lf, 0.011 * hf, 0.004 * lf)))
    parts.append(("plateau", ANTHRACITE, cylindre((0, 0, 0.186 * hf), 0.038 * lf, 0.005 * hf, 0.003 * lf)))
    parts.append(("joint", GRIS, tore((0, 0, 0.169 * hf), 0.0432 * lf, 0.0018 * max(lf, 0.9))))
    parts.append(("buse", ANTHRACITE, boite((0, 0.026 * lf, 0.193 * hf),
                                             (0.015 * lf, 0.010 * lf, 0.006 * hf), 0.004 * lf)))
    parts.append(("ouverture", (0.04, 0.04, 0.05), cylindre((0, 0.026 * lf, 0.1985 * hf),
                                                             0.007 * lf, 0.0009, 0.0003)))
    parts.append(("glissière", GRIS, boite((0, -0.004 * lf, 0.192 * hf),
                                            (0.011 * lf, 0.015 * lf, 0.0035 * hf), 0.0025 * lf)))
    parts.append(("évent", (0.04, 0.04, 0.05), cylindre((0, -0.030 * lf, 0.1915 * hf),
                                                       0.0025 * lf, 0.0008, 0.0002)))
    parts.append(("languette", GRIS, boite((0, -0.041 * lf, 0.187 * hf),
                                            (0.007 * lf, 0.004 * lf, 0.002 * hf), 0.0015 * lf)))
    # Logo café en relief sur le devant (-y).
    zl = 0.100 * hf
    rl = rayon(zl)
    parts.append(("logo", ORANGE, cylindre((0, -rl, zl), 0.0115 * lf, 0.0022, 0.0008, axe="y")))
    parts.append(("médaillon", CREME, cylindre((0, -rl - 0.0018, zl), 0.0072 * lf, 0.0010, 0.0004, axe="y")))
    parts.append(("graine", ORANGE, capsule((0, -rl - 0.0028, zl), 0.0017 * lf, 0.003 * lf, axe="x")))
    r = 0.0435 * lf + 0.004
    return parts, 0.0025, ((-r, -r, 0), (r, r, 0.201 * hf))


def frigo(p):
    parts = [
        ("corps", METAL, boite((0, 0, 0.40), (0.30, 0.325, 0.40), 0.012)),
        ("porte", BLANC, boite((0, -0.325, 0.40), (0.56, 0.004, 0.34), 0.006)),
    ]
    return parts, 0.012, ((-0.30, -0.33, 0), (0.30, 0.33, 0.80))


def lave_linge(p):
    parts = [
        ("corps", METAL, boite((0, 0, 0.425), (0.30, 0.30, 0.425), 0.012)),
        ("porte", BLANC, boite((0, -0.30, 0.425), (0.56, 0.004, 0.36), 0.006)),
    ]
    return parts, 0.012, ((-0.30, -0.31, 0), (0.30, 0.31, 0.85))


def four(p):
    parts = [
        ("corps", METAL, boite((0, 0, 0.225), (0.25, 0.25, 0.225), 0.012)),
        ("porte", BLANC, boite((0, -0.25, 0.225), (0.23, 0.004, 0.19), 0.006)),
    ]
    return parts, 0.012, ((-0.25, -0.26, 0), (0.25, 0.26, 0.45))


def micro_ondes(p):
    return [("corps", BLANC, boite((0, 0, 0.15), (0.25, 0.175, 0.15), 0.01))], 0.0, ((-0.25, -0.175, 0), (0.25, 0.175, 0.30))


def hotte(p):
    return [("corps", METAL, boite((0, 0, 0.20), (0.30, 0.20, 0.20), 0.01))], 0.0, ((-0.30, -0.20, 0), (0.30, 0.20, 0.40))


def radiateur(p):
    return [("radiateur", METAL, boite((0, 0, 0.125), (0.20, 0.15, 0.125), 0.008))], 0.0, ((-0.20, -0.15, 0), (0.20, 0.15, 0.25))


def aspirateur(p):
    return [("corps", NOIR, boite((0, 0, 0.225), (0.175, 0.20, 0.225), 0.015))], 0.0, ((-0.175, -0.20, 0), (0.175, 0.20, 0.45))


def fer_a_repasser(p):
    return [("fer", METAL, boite((0, 0, 0.03), (0.20, 0.15, 0.03), 0.005))], 0.0, ((-0.20, -0.15, 0), (0.20, 0.15, 0.06))


def oiseau(p):
    corps = boite((0, 0, 0.06), (0.05, 0.035, 0.06), 0.008)
    tete = sphere((0, 0, 0.13), 0.035)
    return [
        ("corps", TISSU, corps),
        ("tete", BLANC, tete),
    ], 0.012, ((-0.05, -0.035, 0), (0.05, 0.035, 0.165))


def maison(p):
    corps = boite((0, 0, 0.15), (0.225, 0.175, 0.15), 0.01)
    toit = boite((0, 0, 0.375), (0.25, 0.20, 0.075), 0.01)
    return [
        ("corps", BOIS, corps),
        ("toit", BOIS_FONCE, toit),
    ], 0.012, ((-0.25, -0.20, 0), (0.25, 0.20, 0.45))


def livre(p):
    return [("livre", BOIS, boite((0, 0, 0.0125), (0.10, 0.07, 0.0125), 0.004))], 0.0, ((-0.10, -0.07, 0), (0.10, 0.07, 0.025))


def stylo(p):
    corps = boite((0, 0, 0.02), (0.008, 0.004, 0.02), 0.002)
    bec = boite((0, 0, 0.045), (0.009, 0.005, 0.008), 0.002)
    return [
        ("corps", METAL, corps),
        ("bec", ORANGE, bec),
    ], 0.012, ((-0.009, -0.005, 0), (0.009, 0.005, 0.049))


def chat(p):
    """Chat assis : corps fuselé, poitrine, cou, tête ronde, museau, oreilles, yeux et queue dressée."""
    corps = boite((0, 0.002, 0.055), (0.050, 0.038, 0.055), 0.012)
    poitrine = boite((0, -0.012, 0.075), (0.042, 0.028, 0.045), 0.010)
    cou = boite((0, -0.006, 0.112), (0.034, 0.028, 0.030), 0.008)
    tete = sphere((0, -0.006, 0.152), 0.040)
    museau = boite((0, -0.040, 0.146), (0.022, 0.014, 0.013), 0.006)
    queue = capsule((0, 0.045, 0.085), 0.012, 0.045)
    parts = [
        ("corps", TISSU, corps),
        ("poitrine", TISSU, poitrine),
        ("cou", TISSU, cou),
        ("tete", BLANC, tete),
        ("museau", BLANC, museau),
        ("queue", TISSU, queue),
    ]
    for s in (-1, 1):
        parts.append(("oreille", BLANC, capsule((s * 0.027, -0.004, 0.188), 0.011, 0.012)))
        parts.append(("oeil", NOIR, sphere((s * 0.015, -0.041, 0.165), 0.006)))
    return parts, 0.007, ((-0.055, -0.058, 0), (0.055, 0.062, 0.212))


def chien(p):
    """Chien debout : corps, poitrine, cou, tête, museau, truffe, oreilles, quatre pattes et queue."""
    corps = boite((0, 0.012, 0.155), (0.068, 0.048, 0.088), 0.016)
    poitrine = boite((0, -0.036, 0.150), (0.054, 0.040, 0.070), 0.014)
    cou = boite((0, -0.068, 0.215), (0.040, 0.034, 0.045), 0.010)
    tete = boite((0, -0.104, 0.262), (0.047, 0.044, 0.042), 0.012)
    museau = boite((0, -0.152, 0.246), (0.030, 0.022, 0.024), 0.008)
    queue = capsule((0, 0.058, 0.205), 0.014, 0.055)
    parts = [
        ("corps", TERRE, corps),
        ("poitrine", TERRE, poitrine),
        ("cou", TERRE, cou),
        ("tete", TERRE, tete),
        ("museau", BLANC, museau),
        ("queue", TERRE, queue),
        ("truffe", NOIR, sphere((0, -0.175, 0.252), 0.010)),
    ]
    for s in (-1, 1):
        parts.append(("oreille", BOIS_FONCE, capsule((s * 0.040, -0.098, 0.306), 0.012, 0.018)))
        parts.append(("oeil", NOIR, sphere((s * 0.022, -0.146, 0.276), 0.007)))
        parts.append(("patte avant", TERRE, cylindre((s * 0.042, -0.030, 0.045), 0.023, 0.045, 0.008)))
        parts.append(("patte arriere", TERRE, cylindre((s * 0.042, 0.045, 0.045), 0.025, 0.045, 0.008)))
    return parts, 0.010, ((-0.075, -0.19, 0), (0.075, 0.075, 0.34))


def poisson(p):
    """Poisson couché : corps fuselé, nageoires caudale, dorsale et ventrale, deux yeux."""
    corps = capsule((0, 0, 0.036), 0.030, 0.075, axe="x")
    queue = boite((0.112, 0, 0.036), (0.030, 0.006, 0.028), 0.005)
    dorsale = boite((0, 0, 0.070), (0.042, 0.005, 0.012), 0.004)
    ventrale = boite((0, 0, 0.006), (0.030, 0.004, 0.006), 0.003)
    parts = [
        ("corps", ORANGE, corps),
        ("nageoire caudale", ORANGE, queue),
        ("nageoire dorsale", ORANGE, dorsale),
        ("nageoire ventrale", ORANGE, ventrale),
    ]
    for s in (-1, 1):
        parts.append(("oeil", NOIR, sphere((-0.072, s * 0.029, 0.046), 0.007)))
    return parts, 0.006, ((-0.11, -0.038, 0), (0.145, 0.038, 0.086))


def lave_vaisselle(p):
    """Lave-vaisselle : cuve inox, porte émaillée, poignée, bandeau de commande et bouton."""
    corps = boite((0, 0, 0.22), (0.30, 0.28, 0.22), 0.014)
    porte = boite((0, -0.281, 0.20), (0.27, 0.006, 0.165), 0.008)
    poignee = capsule((0, -0.294, 0.345), 0.012, 0.145, axe="x")
    bandeau = boite((0, -0.278, 0.408), (0.265, 0.012, 0.030), 0.004)
    parts = [
        ("corps", METAL, corps),
        ("porte", BLANC, porte),
        ("poignee", METAL, poignee),
        ("bandeau", NOIR, bandeau),
        ("bouton", METAL, cylindre((0.205, -0.292, 0.408), 0.017, 0.005, 0.002, axe="y")),
    ]
    return parts, 0.008, ((-0.31, -0.31, 0), (0.31, 0.29, 0.44))


def grill(p):
    """Grill électrique : socle, plaque de cuisson, support, poignée bois, pieds et thermostat."""
    corps = boite((0, 0, 0.105), (0.25, 0.19, 0.055), 0.012)
    plaque = boite((0, 0, 0.172), (0.26, 0.20, 0.012), 0.006)
    support = boite((0, -0.213, 0.172), (0.060, 0.020, 0.012), 0.004)
    poignee = capsule((0, -0.238, 0.172), 0.014, 0.095, axe="x")
    parts = [
        ("corps", METAL, corps),
        ("plaque", NOIR, plaque),
        ("support", METAL, support),
        ("poignee", BOIS, poignee),
        ("bouton", METAL, cylindre((0.175, -0.195, 0.105), 0.020, 0.008, 0.003, axe="y")),
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(("pied", NOIR, cylindre((sx * 0.19, sy * 0.14, 0.028), 0.018, 0.028, 0.005)))
    return parts, 0.008, ((-0.27, -0.255, 0), (0.27, 0.21, 0.19))


def frittoir(p):
    """Friteuse : cuve inox arrondie, couvercle bombé, bouton et deux poignées latérales."""
    corps = revolution((0, 0, 0), [(0, 0.130), (0.015, 0.155), (0.145, 0.165), (0.150, 0.150)])
    couvercle = revolution((0, 0, 0.143), [(0, 0.160), (0.020, 0.140), (0.045, 0.070)])
    parts = [
        ("corps", METAL, corps),
        ("couvercle", METAL, couvercle),
        ("bouton", NOIR, sphere((0, 0, 0.195), 0.018)),
    ]
    for s in (-1, 1):
        parts.append(("poignee", NOIR, capsule((s * 0.170, 0, 0.115), 0.014, 0.050, axe="y")))
    return parts, 0.008, ((-0.19, -0.19, 0), (0.19, 0.19, 0.215))


def petrin(p):
    """Pétrin : base, colonne, bras, cuve inox, crochet pétrisseur et bouton de réglage."""
    base = boite((0, 0.02, 0.030), (0.200, 0.160, 0.030), 0.012)
    colonne = boite((0, 0.105, 0.175), (0.040, 0.050, 0.145), 0.010)
    bras = boite((0, 0.020, 0.330), (0.042, 0.145, 0.030), 0.010)
    bol = revolution((0, -0.030, 0.056), [(0, 0.120), (0.020, 0.150), (0.100, 0.160), (0.120, 0.150)], mur=0.010, fond=0.020)
    crochet = capsule((0, -0.030, 0.232), 0.016, 0.070)
    parts = [
        ("base", NOIR, base),
        ("colonne", NOIR, colonne),
        ("bras", NOIR, bras),
        ("bol", METAL, bol),
        ("crochet", METAL, crochet),
        ("bouton", METAL, cylindre((0.150, -0.150, 0.034), 0.030, 0.014, 0.006, axe="y")),
    ]
    return parts, 0.010, ((-0.21, -0.20, 0), (0.21, 0.19, 0.37))


def ski(p):
    """Ski : semelle, planche, spatule relevée, talon, fixation et chaussure."""
    semelle = boite((0, 0, 0.005), (0.300, 0.048, 0.005), 0.004)
    planche = boite((0, 0, 0.016), (0.300, 0.046, 0.008), 0.005)
    spatule = boite((0.295, 0, 0.030), (0.030, 0.044, 0.012), 0.006)
    talon = boite((-0.290, 0, 0.020), (0.025, 0.044, 0.008), 0.005)
    fixation = boite((0, -0.020, 0.033), (0.060, 0.030, 0.010), 0.006)
    chaussure = boite((0, -0.020, 0.058), (0.050, 0.028, 0.016), 0.010)
    parts = [
        ("semelle", NOIR, semelle),
        ("planche", TERRE, planche),
        ("spatule", TERRE, spatule),
        ("talon", TERRE, talon),
        ("fixation", NOIR, fixation),
        ("chaussure", NOIR, chaussure),
    ]
    return parts, 0.006, ((-0.32, -0.05, 0), (0.33, 0.05, 0.078))


OBJETS = {
    "chaise": (chaise, "chaise"), "fauteuil": (fauteuil, "fauteuil"), "tabouret": (tabouret, "tabouret"),
    "table": (table, "table"), "table_basse": (table_basse, "table basse"), "bureau": (bureau, "bureau"),
    "canape": (canape, "canapé"), "lit": (lit, "lit"), "etagere": (etagere, "étagère"), "armoire": (armoire, "armoire"),
    "lampe": (lampe, "lampe"), "lampadaire": (lampadaire, "lampadaire"), "vase": (vase, "vase"),
    "tasse": (tasse, "tasse"), "bol": (bol, "bol"), "verre": (verre, "verre"), "bouteille": (bouteille, "bouteille"),
    "boite": (boite_, "boîte"), "sphere": (sphere_, "sphère"), "robot": (robot, "robot"),
    "robot_roues": (robot_roues, "robot à roues"), "bras_robot": (bras_robot, "bras robotique"),
    "commode": (commode, "commode"), "chevet": (chevet, "table de nuit"), "banc": (banc, "banc"),
    "pouf": (pouf, "pouf"), "coffre": (coffre, "coffre"), "miroir": (miroir, "miroir"),
    "horloge": (horloge, "horloge"), "plante": (plante, "plante"), "ecran": (ecran, "écran"),
    "chaise_bureau": (chaise_bureau, "chaise de bureau"), "buffet": (buffet, "buffet"),
    "casserole": (casserole, "casserole"),
    "bibliotheque": (bibliotheque, "bibliothèque"),
    "vitrine": (vitrine, "vitrine"),
    "dressoir": (dressoir, "dressoir"),
    "meuble_tv": (meuble_tv, "meuble TV"),
    "meuble_chaussures": (meuble_chaussures, "meuble à chaussures"),
    "console": (console, "console"),
    "secretaire": (secretaire, "secrétaire"),
    "casier": (casier, "casier"),
    "coffre_fort": (coffre_fort, "coffre-fort"),
    "bureau_angle": (bureau_angle, "bureau d'angle"),
    "bureau_debout": (bureau_debout, "bureau debout"),
    "table_a_langer": (table_a_langer, "table à langer"),
    "chaise_longue": (chaise_longue, "chaise longue"),
    "chaise_haute": (chaise_haute, "chaise haute"),
    "chaise_pliable": (chaise_pliable, "chaise pliable"),
    "fauteuil_inclinable": (fauteuil_inclinable, "fauteuil inclinable"),
    "canape_angle": (canape_angle, "canapé d'angle"),
    "canape_2_places": (canape_2_places, "canapé 2 places"),
    "canape_3_places": (canape_3_places, "canapé 3 places"),
    "tabouret_bas": (tabouret_bas, "tabouret bas"),
    "lit_double": (lit_double, "lit double"),
    "lit_superpose": (lit_superpose, "lit superposé"),
    "berceau": (berceau, "berceau"),
    "matelas": (matelas, "matelas"),
    "paravent": (paravent, "paravent"),
    "portemanteau": (portemanteau, "portemanteau"),
    "assiette": (assiette, "assiette"),
    "assiette_creuse": (assiette_creuse, "assiette creuse"),
    "soucoupe": (soucoupe, "soucoupe"),
    "plateau": (plateau, "plateau"),
    "carafe": (carafe, "carafe"),
    "pichet": (pichet, "pichet"),
    "theiere": (theiere, "théière"),
    "cafetiere": (cafetiere, "cafetière"),
    "poele": (poele, "poêle"),
    "faitout": (faitout, "faitout"),
    "saladier": (saladier, "saladier"),
    "passoire": (passoire, "passoire"),
    "planche_a_decouper": (planche_a_decouper, "planche à découper"),
    "rouleau_a_patisserie": (rouleau_a_patisserie, "rouleau à pâtisserie"),
    "couteau": (couteau, "couteau"),
    "fourchette": (fourchette, "fourchette"),
    "cuillere": (cuillere, "cuillère"),
    "spatule": (spatule, "spatule"),
    "louche": (louche, "louche"),
    "verre_a_pied": (verre_a_pied, "verre à pied"),
    "flute": (flute, "flûte"),
    "chope": (chope, "chope"),
    "bocal": (bocal, "bocal"),
    "pot_confiture": (pot_confiture, "pot de confiture"),
    "boite_conserves": (boite_conserves, "boîte de conserve"),
    "thermos": (thermos, "thermos"),
    "bouilloire": (bouilloire, "bouilloire"),
    "grille_pain": (grille_pain, "grille-pain"),
    "balance_cuisine": (balance_cuisine, "balance de cuisine"),
    "mixeur": (mixeur, "mixeur"),
    "egouttoir": (egouttoir, "égouttoir"),
    "seau": (seau, "seau"),
    "arrosoir": (arrosoir, "arrosoir"),
    "entonnoir": (entonnoir, "entonnoir"),
    "ordinateur_portable": (ordinateur_portable, "ordinateur portable"),
    "clavier": (clavier, "clavier"),
    "souris": (souris, "souris"),
    "imprimante": (imprimante, "imprimante"),
    "enceinte": (enceinte, "enceinte"),
    "casque": (casque, "casque"),
    "micro": (micro, "micro"),
    "webcam": (webcam, "webcam"),
    "appareil_photo": (appareil_photo, "appareil photo"),
    "camera": (camera, "caméra"),
    "telephone": (telephone, "téléphone"),
    "tablette": (tablette, "tablette"),
    "television": (television, "télévision"),
    "radio": (radio, "radio"),
    "projecteur": (projecteur, "projecteur"),
    "lampe_bureau": (lampe_bureau, "lampe de bureau"),
    "lampion": (lampion, "lampion"),
    "ventilateur": (ventilateur, "ventilateur"),
    "climatiseur": (climatiseur, "climatiseur"),
    "chargeur": (chargeur, "chargeur"),
    "multiprise": (multiprise, "multiprise"),
    "marteau": (marteau, "marteau"),
    "tournevis": (tournevis, "tournevis"),
    "cle_molette": (cle_molette, "clé à molette"),
    "pince": (pince, "pince"),
    "scie": (scie, "scie"),
    "perceuse": (perceuse, "perceuse"),
    "niveau": (niveau, "niveau"),
    "metre_ruban": (metre_ruban, "mètre ruban"),
    "echelle": (echelle, "échelle"),
    "escabeau": (escabeau, "escabeau"),
    "caisse_a_outils": (caisse_a_outils, "caisse à outils"),
    "etau": (etau, "étau"),
    "rouleau_peinture": (rouleau_peinture, "rouleau de peinture"),
    "pinceau": (pinceau, "pinceau"),
    "brouette": (brouette, "brouette"),
    "pot_de_fleur": (pot_de_fleur, "pot de fleurs"),
    "jardiniere": (jardiniere, "jardinière"),
    "arbre": (arbre, "arbre"),
    "buisson": (buisson, "buisson"),
    "balancelle": (balancelle, "balancelle"),
    "tondeuse": (tondeuse, "tondeuse"),
    "pelle": (pelle, "pelle"),
    "rateau": (rateau, "râteau"),
    "barbecue": (barbecue, "barbecue"),
    "parasol": (parasol, "parasol"),
    "lavabo": (lavabo, "lavabo"),
    "baignoire": (baignoire, "baignoire"),
    "douche": (douche, "douche"),
    "toilette": (toilette, "toilettes"),
    "bidet": (bidet, "bidet"),
    "meuble_vasque": (meuble_vasque, "meuble vasque"),
    "porte_serviette": (porte_serviette, "porte-serviettes"),
    "brosse_a_dents": (brosse_a_dents, "brosse à dents"),
    "savon": (savon, "savon"),
    "poubelle": (poubelle, "poubelle"),
    "balance": (balance, "balance"),
    "valise": (valise, "valise"),
    "sac_a_dos": (sac_a_dos, "sac à dos"),
    "sac_a_main": (sac_a_main, "sac à main"),
    "cartable": (cartable, "cartable"),
    "portefeuille": (portefeuille, "portefeuille"),
    "parapluie": (parapluie, "parapluie"),
    "chapeau": (chapeau, "chapeau"),
    "casquette": (casquette, "casquette"),
    "lunettes": (lunettes, "lunettes"),
    "montre": (montre, "montre"),
    "cintre": (cintre, "cintre"),
    "ceinture": (ceinture, "ceinture"),
    "chaussure": (chaussure, "chaussure"),
    "basket": (basket, "basket"),
    "botte": (botte, "botte"),
    "pantoufle": (pantoufle, "pantoufle"),
    "tapis": (tapis, "tapis"),
    "coussin": (coussin, "coussin"),
    "ballon": (ballon, "ballon"),
    "jeu_de_construction": (jeu_de_construction, "jeu de construction"),
    "ours_en_peluche": (ours_en_peluche, "ours en peluche"),
    "voiture_jouet": (voiture_jouet, "voiture jouet"),
    "train_jouet": (train_jouet, "train jouet"),
    "avion_jouet": (avion_jouet, "avion jouet"),
    "bateau_jouet": (bateau_jouet, "bateau jouet"),
    "toupie": (toupie, "toupie"),
    "puzzle": (puzzle, "puzzle"),
    "des": (des, "dés"),
    "voiture": (voiture, "voiture"),
    "camion": (camion, "camion"),
    "bus": (bus, "bus"),
    "velo": (velo, "vélo"),
    "trottinette": (trottinette, "trottinette"),
    "gueridon": (gueridon, "guéridon"),
    "banquette": (banquette, "banquette"),
    "banc_public": (banc_public, "banc public"),
    "chaise_empilable": (chaise_empilable, "chaise empilable"),
    "chaise_enfant": (chaise_enfant, "chaise enfant"),
    "transat": (transat, "transat"),
    "hamac": (hamac, "hamac"),
    "vaisselier": (vaisselier, "vaisselier"),
    "semainier": (semainier, "semainier"),
    "chiffonnier": (chiffonnier, "chiffonnier"),
    "meuble_entree": (meuble_entree, "meuble d'entrée"),
    "meuble_angle": (meuble_angle, "meuble d'angle"),
    "desserte": (desserte, "desserte"),
    "table_dehors": (table_dehors, "table de dehors"),
    "table_pliante": (table_pliante, "table pliante"),
    "table_bistrot": (table_bistrot, "table bistrot"),
    "lit_enfant": (lit_enfant, "lit enfant"),
    "lit_banquette": (lit_banquette, "lit banquette"),
    "tete_de_lit": (tete_de_lit, "tête de lit"),
    "sommier": (sommier, "sommier"),
    "penderie": (penderie, "penderie"),
    "vestiaire": (vestiaire, "vestiaire"),
    "comptoir": (comptoir, "comptoir"),
    "etagere_murale": (etagere_murale, "étagère murale"),
    "poivrier": (poivrier, "poivrier"),
    "saliere": (saliere, "salière"),
    "moutardier": (moutardier, "moutardier"),
    "huilier": (huilier, "huilier"),
    "vinaigrier": (vinaigrier, "vinaigrier"),
    "sucrier": (sucrier, "sucrier"),
    "ramequin": (ramequin, "ramequin"),
    "cocotte": (cocotte, "cocotte"),
    "sauteuse": (sauteuse, "sauteuse"),
    "wok": (wok, "wok"),
    "marmite": (marmite, "marmite"),
    "poissonniere": (poissonniere, "poissonnière"),
    "couscoussier": (couscoussier, "couscoussier"),
    "planche_a_fromage": (planche_a_fromage, "planche à fromage"),
    "rape": (rape, "râpe"),
    "presse_ail": (presse_ail, "presse-ail"),
    "ouvre_bouteille": (ouvre_bouteille, "ouvre-bouteille"),
    "tire_bouchon": (tire_bouchon, "tire-bouchon"),
    "decapsuleur": (decapsuleur, "décapsuleur"),
    "emporte_piece": (emporte_piece, "emporte-pièce"),
    "moule_a_gateau": (moule_a_gateau, "moule à gâteau"),
    "soupiere": (soupiere, "soupière"),
    "scanner": (scanner, "scanner"),
    "photocopieur": (photocopieur, "photocopieur"),
    "fax": (fax, "fax"),
    "modem": (modem, "modem"),
    "routeur": (routeur, "routeur"),
    "disque_dur_externe": (disque_dur_externe, "disque dur externe"),
    "cle_usb": (cle_usb, "clé USB"),
    "moniteur": (moniteur, "moniteur"),
    "manette": (manette, "manette"),
    "console_jeu": (console_jeu, "console de jeu"),
    "platine_vinyle": (platine_vinyle, "platine vinyle"),
    "amplificateur": (amplificateur, "amplificateur"),
    "table_de_mixage": (table_de_mixage, "table de mixage"),
    "pied_de_micro": (pied_de_micro, "pied de micro"),
    "ring_light": (ring_light, "ring light"),
    "trepied_photo": (trepied_photo, "trépied photo"),
    "drone": (drone, "drone"),
    "gps": (gps, "GPS"),
    "visseuse": (visseuse, "visseuse"),
    "meuleuse": (meuleuse, "meuleuse"),
    "ponceuse": (ponceuse, "ponceuse"),
    "scie_circulaire": (scie_circulaire, "scie circulaire"),
    "scie_sauteuse": (scie_sauteuse, "scie sauteuse"),
    "rabot": (rabot, "rabot"),
    "ciseau_a_bois": (ciseau_a_bois, "ciseau à bois"),
    "serre_joint": (serre_joint, "serre-joint"),
    "maillet": (maillet, "maillet"),
    "burin": (burin, "burin"),
    "lime": (lime, "lime"),
    "meche": (meche, "mèche"),
    "equerre": (equerre, "équerre"),
    "reglet": (reglet, "réglet"),
    "compas": (compas, "compas"),
    "haie": (haie, "haie"),
    "potager": (potager, "potager"),
    "serre": (serre, "serre"),
    "composteur": (composteur, "composteur"),
    "abri_de_jardin": (abri_de_jardin, "abri de jardin"),
    "nichoir": (nichoir, "nichoir"),
    "mangeoire_a_oiseaux": (mangeoire_a_oiseaux, "mangeoire à oiseaux"),
    "fontaine": (fontaine, "fontaine"),
    "treillis": (treillis, "treillis"),
    "pergola": (pergola, "pergola"),
    "colonne_de_douche": (colonne_de_douche, "colonne de douche"),
    "paroi_de_douche": (paroi_de_douche, "paroi de douche"),
    "armoire_de_toilette": (armoire_de_toilette, "armoire de toilette"),
    "etagere_de_salle_de_bain": (etagere_de_salle_de_bain, "étagère de salle de bain"),
    "distributeur_de_savon": (distributeur_de_savon, "distributeur de savon"),
    "gobelet_a_dents": (gobelet_a_dents, "gobelet à dents"),
    "brosse_a_cheveux": (brosse_a_cheveux, "brosse à cheveux"),
    "seche_cheveux": (seche_cheveux, "sèche-cheveux"),
    "tabouret_de_bain": (tabouret_de_bain, "tabouret de bain"),
    "rideau_de_douche": (rideau_de_douche, "rideau de douche"),
    "besace": (besace, "besace"),
    "sacoche": (sacoche, "sacoche"),
    "sac_banane": (sac_banane, "sac banane"),
    "cabas": (cabas, "cabas"),
    "panier": (panier, "panier"),
    "pochette": (pochette, "pochette"),
    "etui_a_lunettes": (etui_a_lunettes, "étui à lunettes"),
    "porte_cles": (porte_cles, "porte-clés"),
    "cravate": (cravate, "cravate"),
    "noeud_papillon": (noeud_papillon, "noeud papillon"),
    "foulard": (foulard, "foulard"),
    "echarpe": (echarpe, "écharpe"),
    "gants": (gants, "gants"),
    "sandale": (sandale, "sandale"),
    "tong": (tong, "tong"),
    "mocassin": (mocassin, "mocassin"),
    "escarpin": (escarpin, "escarpin"),
    "bottine": (bottine, "bottine"),
    "chausson": (chausson, "chausson"),
    "chaussette": (chaussette, "chaussette"),
    "pyjama": (pyjama, "pyjama"),
    "chemise": (chemise, "chemise"),
    "robe": (robe, "robe"),
    "poupee": (poupee, "poupée"),
    "figurine": (figurine, "figurine"),
    "cerf_volant": (cerf_volant, "cerf-volant"),
    "ballon_de_basket": (ballon_de_basket, "ballon de basket"),
    "raquette": (raquette, "raquette"),
    "club_de_golf": (club_de_golf, "club de golf"),
    "batte_de_baseball": (batte_de_baseball, "batte de baseball"),
    "jeu_de_dames": (jeu_de_dames, "jeu de dames"),
    "jeu_d_echecs": (jeu_d_echecs, "jeu d'échecs"),
    "cartes_a_jouer": (cartes_a_jouer, "cartes à jouer"),
    "yoyo": (yoyo, "yoyo"),
    "cerceau": (cerceau, "cerceau"),
    "corde_a_sauter": (corde_a_sauter, "corde à sauter"),
    "skateboard": (skateboard, "skateboard"),
    "camion_de_pompier": (camion_de_pompier, "camion de pompiers"),
    "grue_jouet": (grue_jouet, "grue jouet"),
    "tracteur_jouet": (tracteur_jouet, "tracteur jouet"),
    "pelleteuse_jouet": (pelleteuse_jouet, "pelleteuse jouet"),
    "moto": (moto, "moto"),
    "scooter": (scooter, "scooter"),
    "quad": (quad, "quad"),
    "tracteur": (tracteur, "tracteur"),
    "pelleteuse": (pelleteuse, "pelleteuse"),
    "grue": (grue, "grue"),
    "ambulance": (ambulance, "ambulance"),
    "benne": (benne, "benne"),
    "taxi": (taxi, "taxi"),
    "fourgon": (fourgon, "fourgon"),
    "gobelet_jetable": (gobelet_jetable, "gobelet jetable"),
    "gobelet_de_voyage": (gobelet_de_voyage, "gobelet de voyage"),
    "gobelet_en_carton": (gobelet_en_carton, "gobelet en carton"),
    "gobelet_carton_blanc": (gobelet_carton_blanc, "gobelet carton blanc"),
    "fourreau_de_telephone": (fourreau_de_telephone, "fourreau de téléphone"),
    "coque_android": (coque_android, "coque Android"),
    "frigo": (frigo, "frigo"),
    "lave_linge": (lave_linge, "lave-linge"),
    "four": (four, "four"),
    "micro_ondes": (micro_ondes, "micro-ondes"),
    "hotte": (hotte, "hotte"),
    "radiateur": (radiateur, "radiateur"),
    "aspirateur": (aspirateur, "aspirateur"),
    "fer_a_repasser": (fer_a_repasser, "fer-a-repasser"),
    "oiseau": (oiseau, "oiseau"),
    "maison": (maison, "maison"),
    "livre": (livre, "livre"),
    "stylo": (stylo, "stylo"),
    "chat": (chat, "chat"),
    "chien": (chien, "chien"),
    "poisson": (poisson, "poisson"),
    "lave_vaisselle": (lave_vaisselle, "lave-vaisselle"),
    "grill": (grill, "grill"),
    "frittoir": (frittoir, "friteuse"),
    "petrin": (petrin, "petrin"),
    "ski": (ski, "ski"),
}
NOMS = [libelle for _, libelle in OBJETS.values()]

MOTS = {
    "chaise": "chaise", "chaises": "chaise", "fauteuil": "fauteuil", "fauteuils": "fauteuil",
    "tabouret": "tabouret", "tabourets": "tabouret", "table": "table", "tables": "table",
    "bureau": "bureau", "canape": "canape", "canapes": "canape", "sofa": "canape", "lit": "lit", "lits": "lit",
    "etagere": "etagere", "etageres": "etagere", "bibliotheque": "etagere", "armoire": "armoire", "armoires": "armoire",
    "lampe": "lampe", "lampes": "lampe", "lampadaire": "lampadaire", "vase": "vase", "vases": "vase",
    "tasse": "tasse", "tasses": "tasse", "mug": "tasse", "bol": "bol", "bols": "bol", "verre": "verre", "verres": "verre",
    "bouteille": "bouteille", "bouteilles": "bouteille", "boite": "boite", "cube": "boite", "caisse": "boite",
    "sphere": "sphere", "boule": "sphere", "balle": "sphere", "robot": "robot", "robots": "robot",
    "commode": "commode", "commodes": "commode", "chevet": "chevet", "chevets": "chevet",
    "banc": "banc", "bancs": "banc", "banquette": "banc", "banquettes": "banc",
    "pouf": "pouf", "poufs": "pouf", "ottomane": "pouf", "ottomanes": "pouf",
    "coffre": "coffre", "coffres": "coffre", "coffret": "coffre", "malle": "coffre", "malles": "coffre",
    "miroir": "miroir", "miroirs": "miroir", "psyche": "miroir",
    "horloge": "horloge", "horloges": "horloge", "pendule": "horloge", "pendules": "horloge",
    "reveil": "horloge", "reveils": "horloge",
    "plante": "plante", "plantes": "plante", "vegetal": "plante", "vegetaux": "plante",
    "fleur": "plante", "fleurs": "plante", "arbuste": "plante", "arbustes": "plante",
    "ecran": "ecran", "ecrans": "ecran", "moniteur": "ecran", "moniteurs": "ecran",
    "buffet": "buffet", "buffets": "buffet", "vaisselier": "buffet", "vaisseliers": "buffet",
    "casserole": "casserole", "casseroles": "casserole", "marmite": "casserole", "marmites": "casserole",
    "appareil": "appareil_photo",
    "appareils": "appareil_photo",
    "arbre": "arbre",
    "arbres": "arbre",
    "arrosoir": "arrosoir",
    "arrosoirs": "arrosoir",
    "assiette": "assiette",
    "assiettes": "assiette",
    "auto": "voiture",
    "autos": "voiture",
    "bagnole": "voiture",
    "bagnoles": "voiture",
    "baignoire": "baignoire",
    "baignoires": "baignoire",
    "balance": "balance",
    "balancelle": "balancelle",
    "balancelles": "balancelle",
    "balances": "balance",
    "ballon": "ballon",
    "ballons": "ballon",
    "barbecue": "barbecue",
    "barbecues": "barbecue",
    "basket": "basket",
    "baskets": "basket",
    "berceau": "berceau",
    "berceaux": "berceau",
    "biblio": "bibliotheque",
    "bibliotheque": "bibliotheque",
    "bibliotheques": "bibliotheque",
    "bidet": "bidet",
    "bidets": "bidet",
    "bocal": "bocal",
    "bocalaux": "bocal",
    "botte": "botte",
    "bottes": "botte",
    "bouilloire": "bouilloire",
    "bouilloires": "bouilloire",
    "brosse": "brosse_a_dents",
    "brosses": "brosse_a_dents",
    "brouette": "brouette",
    "brouettes": "brouette",
    "buisson": "buisson",
    "buissons": "buisson",
    "bus": "bus",
    "cafetiere": "cafetiere",
    "cafetieres": "cafetiere",
    "camera": "camera",
    "cameras": "camera",
    "camion": "camion",
    "camions": "camion",
    "carafe": "carafe",
    "carafes": "carafe",
    "cartable": "cartable",
    "cartables": "cartable",
    "casier": "casier",
    "casiers": "casier",
    "casque": "casque",
    "casques": "casque",
    "casquette": "casquette",
    "casquettes": "casquette",
    "ceinture": "ceinture",
    "ceintures": "ceinture",
    "chapeau": "chapeau",
    "chapeaux": "chapeau",
    "chargeur": "chargeur",
    "chargeurs": "chargeur",
    "chaussure": "chaussure",
    "chaussures": "chaussure",
    "chope": "chope",
    "chopes": "chope",
    "cintre": "cintre",
    "cintres": "cintre",
    "clavier": "clavier",
    "claviers": "clavier",
    "cle": "cle_molette",
    "cles": "cle_molette",
    "climatiseur": "climatiseur",
    "climatiseurs": "climatiseur",
    "console": "console",
    "consoles": "console",
    "coussin": "coussin",
    "coussins": "coussin",
    "couteau": "couteau",
    "couteaux": "couteau",
    "cuillere": "cuillere",
    "cuilleres": "cuillere",
    "douche": "douche",
    "douches": "douche",
    "dressoir": "dressoir",
    "dressoirs": "dressoir",
    "echelle": "echelle",
    "echelles": "echelle",
    "egouttoir": "egouttoir",
    "egouttoirs": "egouttoir",
    "enceinte": "enceinte",
    "enceintes": "enceinte",
    "entonnoir": "entonnoir",
    "entonnoirs": "entonnoir",
    "escabeau": "escabeau",
    "escabeaux": "escabeau",
    "etau": "etau",
    "etaus": "etau",
    "faitout": "faitout",
    "faitouts": "faitout",
    "flute": "flute",
    "flutes": "flute",
    "fourchette": "fourchette",
    "fourchettes": "fourchette",
    "imprimante": "imprimante",
    "imprimantes": "imprimante",
    "jardiniere": "jardiniere",
    "jardinieres": "jardiniere",
    "jeu": "jeu_de_construction",
    "jeux": "jeu_de_construction",
    "lampion": "lampion",
    "lampions": "lampion",
    "lavabo": "lavabo",
    "lavabos": "lavabo",
    "louche": "louche",
    "louches": "louche",
    "lunettes": "lunettes",
    "marteau": "marteau",
    "marteaux": "marteau",
    "matelas": "matelas",
    "metre": "metre_ruban",
    "metres": "metre_ruban",
    "meuble": "meuble_tv",
    "meubles": "meuble_tv",
    "micro": "micro",
    "micros": "micro",
    "mixeur": "mixeur",
    "mixeurs": "mixeur",
    "montre": "montre",
    "montres": "montre",
    "multiprise": "multiprise",
    "multiprises": "multiprise",
    "niveau": "niveau",
    "niveaux": "niveau",
    "ordi": "ordinateur_portable",
    "ordinateur": "ordinateur_portable",
    "ordinateurs": "ordinateur_portable",
    "ordis": "ordinateur_portable",
    "pantoufle": "pantoufle",
    "pantoufles": "pantoufle",
    "parapluie": "parapluie",
    "parapluies": "parapluie",
    "parasol": "parasol",
    "parasols": "parasol",
    "paravent": "paravent",
    "paravents": "paravent",
    "passoire": "passoire",
    "passoires": "passoire",
    "pelle": "pelle",
    "pelles": "pelle",
    "perceuse": "perceuse",
    "perceuses": "perceuse",
    "phone": "telephone",
    "phones": "telephone",
    "pichet": "pichet",
    "pichets": "pichet",
    "pince": "pince",
    "pinceau": "pinceau",
    "pinceaux": "pinceau",
    "pinces": "pince",
    "planche": "planche_a_decouper",
    "planches": "planche_a_decouper",
    "plateau": "plateau",
    "plateaux": "plateau",
    "poele": "poele",
    "poeles": "poele",
    "portable": "telephone",
    "portables": "telephone",
    "porte": "porte_serviette",
    "portefeuille": "portefeuille",
    "portefeuilles": "portefeuille",
    "portemanteau": "portemanteau",
    "portemanteaux": "portemanteau",
    "portes": "porte_serviette",
    "pot": "pot_de_fleur",
    "pots": "pot_de_fleur",
    "poubelle": "poubelle",
    "poubelles": "poubelle",
    "projecteur": "projecteur",
    "projecteurs": "projecteur",
    "puzzle": "puzzle",
    "puzzles": "puzzle",
    "radio": "radio",
    "radios": "radio",
    "rateau": "rateau",
    "rateaux": "rateau",
    "rouleau": "rouleau_peinture",
    "rouleaux": "rouleau_peinture",
    "sac": "sac_a_main",
    "sacs": "sac_a_main",
    "saladier": "saladier",
    "saladiers": "saladier",
    "savon": "savon",
    "savons": "savon",
    "scie": "scie",
    "scies": "scie",
    "seau": "seau",
    "seaux": "seau",
    "secretaire": "secretaire",
    "secretaires": "secretaire",
    "soucoupe": "soucoupe",
    "soucoupes": "soucoupe",
    "souris": "souris",
    "spatule": "spatule",
    "spatules": "spatule",
    "tablette": "tablette",
    "tablettes": "tablette",
    "tapis": "tapis",
    "tele": "television",
    "telephone": "telephone",
    "telephones": "telephone",
    "teles": "television",
    "television": "television",
    "televisions": "television",
    "theiere": "theiere",
    "theieres": "theiere",
    "thermos": "thermos",
    "toilette": "toilette",
    "toilettes": "toilette",
    "tondeuse": "tondeuse",
    "tondeuses": "tondeuse",
    "toupie": "toupie",
    "toupies": "toupie",
    "tournevis": "tournevis",
    "trottinette": "trottinette",
    "trottinettes": "trottinette",
    "tv": "television",
    "valise": "valise",
    "valises": "valise",
    "vasque": "meuble_vasque",
    "vasques": "meuble_vasque",
    "velo": "velo",
    "velos": "velo",
    "ventilateur": "ventilateur",
    "ventilateurs": "ventilateur",
    "vitrine": "vitrine",
    "vitrines": "vitrine",
    "voiture": "voiture",
    "voitures": "voiture",
    "webcam": "webcam",
    "webcams": "webcam",
    "gueridon": "gueridon",
    "gueridons": "gueridon",
    "banquette": "banquette",
    "banquettes": "banquette",
    "transat": "transat",
    "transats": "transat",
    "hamac": "hamac",
    "hamacs": "hamac",
    "vaisselier": "vaisselier",
    "vaisseliers": "vaisselier",
    "semainier": "semainier",
    "semainiers": "semainier",
    "chiffonnier": "chiffonnier",
    "chiffonniers": "chiffonnier",
    "desserte": "desserte",
    "dessertes": "desserte",
    "sommier": "sommier",
    "sommiers": "sommier",
    "penderie": "penderie",
    "penderies": "penderie",
    "vestiaire": "vestiaire",
    "vestiaires": "vestiaire",
    "comptoir": "comptoir",
    "comptoirs": "comptoir",
    "poivrier": "poivrier",
    "poivriers": "poivrier",
    "saliere": "saliere",
    "salieres": "saliere",
    "moutardier": "moutardier",
    "moutardiers": "moutardier",
    "huilier": "huilier",
    "huiliers": "huilier",
    "vinaigrier": "vinaigrier",
    "vinaigriers": "vinaigrier",
    "sucrier": "sucrier",
    "sucriers": "sucrier",
    "ramequin": "ramequin",
    "ramequins": "ramequin",
    "cocotte": "cocotte",
    "cocottes": "cocotte",
    "sauteuse": "sauteuse",
    "sauteuses": "sauteuse",
    "wok": "wok",
    "woks": "wok",
    "marmite": "marmite",
    "marmites": "marmite",
    "poissonniere": "poissonniere",
    "poissonnieres": "poissonniere",
    "couscoussier": "couscoussier",
    "couscoussiers": "couscoussier",
    "rape": "rape",
    "rapes": "rape",
    "decapsuleur": "decapsuleur",
    "decapsuleurs": "decapsuleur",
    "soupiere": "soupiere",
    "soupieres": "soupiere",
    "scanner": "scanner",
    "scanners": "scanner",
    "photocopieur": "photocopieur",
    "photocopieurs": "photocopieur",
    "fax": "fax",
    "faxs": "fax",
    "modem": "modem",
    "modems": "modem",
    "routeur": "routeur",
    "routeurs": "routeur",
    "moniteur": "moniteur",
    "moniteurs": "moniteur",
    "manette": "manette",
    "manettes": "manette",
    "amplificateur": "amplificateur",
    "amplificateurs": "amplificateur",
    "drone": "drone",
    "drones": "drone",
    "gp": "gps",
    "gps": "gps",
    "visseuse": "visseuse",
    "visseuses": "visseuse",
    "meuleuse": "meuleuse",
    "meuleuses": "meuleuse",
    "ponceuse": "ponceuse",
    "ponceuses": "ponceuse",
    "rabot": "rabot",
    "rabots": "rabot",
    "maillet": "maillet",
    "maillets": "maillet",
    "burin": "burin",
    "burins": "burin",
    "lime": "lime",
    "limes": "lime",
    "meche": "meche",
    "meches": "meche",
    "equerre": "equerre",
    "equerres": "equerre",
    "reglet": "reglet",
    "reglets": "reglet",
    "compa": "compas",
    "compas": "compas",
    "haie": "haie",
    "haies": "haie",
    "potager": "potager",
    "potagers": "potager",
    "serre": "serre",
    "serres": "serre",
    "composteur": "composteur",
    "composteurs": "composteur",
    "nichoir": "nichoir",
    "nichoirs": "nichoir",
    "fontaine": "fontaine",
    "fontaines": "fontaine",
    "treilli": "treillis",
    "treillis": "treillis",
    "pergola": "pergola",
    "pergolas": "pergola",
    "besace": "besace",
    "besaces": "besace",
    "sacoche": "sacoche",
    "sacoches": "sacoche",
    "caba": "cabas",
    "cabas": "cabas",
    "panier": "panier",
    "paniers": "panier",
    "pochette": "pochette",
    "pochettes": "pochette",
    "cravate": "cravate",
    "cravates": "cravate",
    "foulard": "foulard",
    "foulards": "foulard",
    "echarpe": "echarpe",
    "echarpes": "echarpe",
    "gant": "gants",
    "gants": "gants",
    "sandale": "sandale",
    "sandales": "sandale",
    "tong": "tong",
    "tongs": "tong",
    "mocassin": "mocassin",
    "mocassins": "mocassin",
    "escarpin": "escarpin",
    "escarpins": "escarpin",
    "bottine": "bottine",
    "bottines": "bottine",
    "chausson": "chausson",
    "chaussons": "chausson",
    "chaussette": "chaussette",
    "chaussettes": "chaussette",
    "pyjama": "pyjama",
    "pyjamas": "pyjama",
    "chemise": "chemise",
    "chemises": "chemise",
    "robe": "robe",
    "robes": "robe",
    "poupee": "poupee",
    "poupees": "poupee",
    "figurine": "figurine",
    "figurines": "figurine",
    "raquette": "raquette",
    "raquettes": "raquette",
    "yoyo": "yoyo",
    "yoyos": "yoyo",
    "cerceau": "cerceau",
    "cerceaus": "cerceau",
    "skateboard": "skateboard",
    "skateboards": "skateboard",
    "moto": "moto",
    "motos": "moto",
    "scooter": "scooter",
    "scooters": "scooter",
    "quad": "quad",
    "quads": "quad",
    "tracteur": "tracteur",
    "tracteurs": "tracteur",
    "pelleteuse": "pelleteuse",
    "pelleteuses": "pelleteuse",
    "grue": "grue",
    "grues": "grue",
    "ambulance": "ambulance",
    "ambulances": "ambulance",
    "benne": "benne",
    "bennes": "benne",
    "taxi": "taxi",
    "taxis": "taxi",
    "fourgon": "fourgon",
    "fourgons": "fourgon",
    "gobelet": "gobelet_jetable",
    "gobelets": "gobelet_jetable",
    "tumbler": "gobelet_de_voyage",
    "tumblers": "gobelet_de_voyage",
    "fourreau": "fourreau_de_telephone",
    "fourreaux": "fourreau_de_telephone",
    "foureau": "fourreau_de_telephone",
    "foureaux": "fourreau_de_telephone",
    "etui": "fourreau_de_telephone",
    "etuis": "fourreau_de_telephone",
    "coque": "coque_android",
    "coques": "coque_android",
    "protege": "coque_android",
    "proteges": "coque_android",
    "android": "coque_android",
    "androide": "coque_android",
    "androides": "coque_android",
    "androids": "coque_android",
    "frigo": "frigo",
    "refrigateur": "frigo",
    "refrigerateur": "frigo",
    "four": "four",
    "hotte": "hotte",
    "radiateur": "radiateur",
    "aspirateur": "aspirateur",
    "oiseau": "oiseau",
    "oiseaux": "oiseau",
    "maison": "maison",
    "maisons": "maison",
    "livre": "livre",
    "livres": "livre",
    "stylo": "stylo",
    "stylos": "stylo",
    "chat": "chat",
    "chien": "chien",
    "poisson": "poisson",
    "lave_vaisselle": "lave-vaisselle",
    "grill": "grill",
    "frittoir": "frittoir",
    "friteuse": "frittoir",
    "friteuses": "frittoir",
    "petrin": "petrin",
    "ski": "ski",
}


EXPRESSIONS = {
    ('etagere', 'de', 'salle', 'de', 'bain'): 'etagere_de_salle_de_bain',
    ('abri', 'de', 'jardin'): 'abri_de_jardin',
    ('armoire', 'de', 'toilette'): 'armoire_de_toilette',
    ('ballon', 'de', 'basket'): 'ballon_de_basket',
    ('batte', 'de', 'baseball'): 'batte_de_baseball',
    ('brosse', 'a', 'cheveu'): 'brosse_a_cheveux',
    ('brosse', 'a', 'cheveux'): 'brosse_a_cheveux',
    ('camion', 'de', 'pompier'): 'camion_de_pompier',
    ('camion', 'de', 'pompiers'): 'camion_de_pompier',
    ('cartes', 'a', 'jouer'): 'cartes_a_jouer',
    ('ciseau', 'a', 'boi'): 'ciseau_a_bois',
    ('ciseau', 'a', 'bois'): 'ciseau_a_bois',
    ('club', 'de', 'golf'): 'club_de_golf',
    ('colonne', 'de', 'douche'): 'colonne_de_douche',
    ('console', 'de', 'jeu'): 'console_jeu',
    ('corde', 'a', 'sauter'): 'corde_a_sauter',
    ('disque', 'dur', 'externe'): 'disque_dur_externe',
    ('distributeur', 'de', 'savon'): 'distributeur_de_savon',
    ('etagere', 'salle', 'bain'): 'etagere_de_salle_de_bain',
    ('etui', 'a', 'lunette'): 'etui_a_lunettes',
    ('etui', 'a', 'lunettes'): 'etui_a_lunettes',
    ('gobelet', 'a', 'dent'): 'gobelet_a_dents',
    ('gobelet', 'a', 'dents'): 'gobelet_a_dents',
    ('jeu', 'd', 'echec'): 'jeu_d_echecs',
    ('jeu', 'd', 'echecs'): 'jeu_d_echecs',
    ('jeu', 'de', 'dame'): 'jeu_de_dames',
    ('jeu', 'de', 'dames'): 'jeu_de_dames',
    ('mangeoire', 'a', 'oiseau'): 'mangeoire_a_oiseaux',
    ('mangeoire', 'a', 'oiseaux'): 'mangeoire_a_oiseaux',
    ('meuble', 'd', 'angle'): 'meuble_angle',
    ('meuble', 'd', 'entree'): 'meuble_entree',
    ('moule', 'a', 'gateau'): 'moule_a_gateau',
    ('paroi', 'de', 'douche'): 'paroi_de_douche',
    ('pied', 'de', 'micro'): 'pied_de_micro',
    ('planche', 'a', 'fromage'): 'planche_a_fromage',
    ('rideau', 'de', 'douche'): 'rideau_de_douche',
    ('table', 'de', 'dehor'): 'table_dehors',
    ('table', 'de', 'dehors'): 'table_dehors',
    ('table', 'de', 'mixage'): 'table_de_mixage',
    ('tabouret', 'de', 'bain'): 'tabouret_de_bain',
    ('tete', 'de', 'lit'): 'tete_de_lit',
    ('abri', 'jardin'): 'abri_de_jardin',
    ('armoire', 'toilette'): 'armoire_de_toilette',
    ('ballon', 'basket'): 'ballon_de_basket',
    ('banc', 'public'): 'banc_public',
    ('batte', 'baseball'): 'batte_de_baseball',
    ('brosse', 'cheveux'): 'brosse_a_cheveux',
    ('camion', 'pompiers'): 'camion_de_pompier',
    ('cartes', 'jouer'): 'cartes_a_jouer',
    ('cerf', 'volant'): 'cerf_volant',
    ('chaise', 'empilable'): 'chaise_empilable',
    ('chaise', 'enfant'): 'chaise_enfant',
    ('ciseau', 'bois'): 'ciseau_a_bois',
    ('cle', 'usb'): 'cle_usb',
    ('club', 'golf'): 'club_de_golf',
    ('colonne', 'douche'): 'colonne_de_douche',
    ('console', 'jeu'): 'console_jeu',
    ('corde', 'sauter'): 'corde_a_sauter',
    ('distributeur', 'savon'): 'distributeur_de_savon',
    ('emporte', 'piece'): 'emporte_piece',
    ('etagere', 'murale'): 'etagere_murale',
    ('etui', 'lunettes'): 'etui_a_lunettes',
    ('gobelet', 'dents'): 'gobelet_a_dents',
    ('grue', 'jouet'): 'grue_jouet',
    ('jeu', 'dames'): 'jeu_de_dames',
    ('jeu', 'echecs'): 'jeu_d_echecs',
    ('lit', 'banquette'): 'lit_banquette',
    ('lit', 'enfant'): 'lit_enfant',
    ('mangeoire', 'oiseaux'): 'mangeoire_a_oiseaux',
    ('meuble', 'angle'): 'meuble_angle',
    ('meuble', 'entree'): 'meuble_entree',
    ('moule', 'gateau'): 'moule_a_gateau',
    ('noeud', 'papillon'): 'noeud_papillon',
    ('ouvre', 'bouteille'): 'ouvre_bouteille',
    ('paroi', 'douche'): 'paroi_de_douche',
    ('pelleteuse', 'jouet'): 'pelleteuse_jouet',
    ('pied', 'micro'): 'pied_de_micro',
    ('planche', 'fromage'): 'planche_a_fromage',
    ('platine', 'vinyle'): 'platine_vinyle',
    ('porte', 'cle'): 'porte_cles',
    ('porte', 'cles'): 'porte_cles',
    ('presse', 'ail'): 'presse_ail',
    ('rideau', 'douche'): 'rideau_de_douche',
    ('ring', 'light'): 'ring_light',
    ('sac', 'banane'): 'sac_banane',
    ('scie', 'circulaire'): 'scie_circulaire',
    ('scie', 'sauteuse'): 'scie_sauteuse',
    ('seche', 'cheveu'): 'seche_cheveux',
    ('seche', 'cheveux'): 'seche_cheveux',
    ('serre', 'joint'): 'serre_joint',
    ('table', 'bistrot'): 'table_bistrot',
    ('table', 'dehors'): 'table_dehors',
    ('table', 'mixage'): 'table_de_mixage',
    ('table', 'pliante'): 'table_pliante',
    ('tabouret', 'bain'): 'tabouret_de_bain',
    ('tete', 'lit'): 'tete_de_lit',
    ('tire', 'bouchon'): 'tire_bouchon',
    ('tracteur', 'jouet'): 'tracteur_jouet',
    ('trepied', 'photo'): 'trepied_photo',
    ('gobelet', 'en', 'carton', 'blanc'): 'gobelet_carton_blanc',
    ('gobelet', 'carton', 'blanc'): 'gobelet_carton_blanc',
    ('gobelet', 'en', 'carton', '12', 'oz'): 'gobelet_carton_blanc',
    ('gobelet', 'carton', '12', 'oz'): 'gobelet_carton_blanc',
    ('gobelet', 'en', 'carton'): 'gobelet_en_carton',
    ('gobelet', 'de', 'carton'): 'gobelet_en_carton',
    ('gobelet', 'carton'): 'gobelet_en_carton',
    ('tasse', 'en', 'carton'): 'gobelet_en_carton',
    ('tasse', 'carton'): 'gobelet_en_carton',
    ('gobelet', 'a', 'cafe'): 'gobelet_en_carton',
    ('gobelet', 'de', 'cafe'): 'gobelet_en_carton',
    ('gobelet', 'cafe'): 'gobelet_en_carton',
    ('gobelet', 'en', 'papier'): 'gobelet_en_carton',
    ('gobelet', 'de', 'papier'): 'gobelet_en_carton',
    ('gobelet', 'papier'): 'gobelet_en_carton',
    ('tasse', 'en', 'papier'): 'gobelet_en_carton',
    ('tasse', 'papier'): 'gobelet_en_carton',
    ('gobelet', 'de', 'voyage'): 'gobelet_de_voyage',
    ('tasse', 'de', 'voyage'): 'gobelet_de_voyage',
    ('mug', 'de', 'voyage'): 'gobelet_de_voyage',
    ('gobelet', 'voyage'): 'gobelet_de_voyage',
    ('tasse', 'voyage'): 'gobelet_de_voyage',
    ('gobelet', 'isotherme'): 'gobelet_de_voyage',
    ('tasse', 'isotherme'): 'gobelet_de_voyage',
    ('gobelet', 'thermos'): 'gobelet_de_voyage',
    ('gobelet', '12', 'oz'): 'gobelet_carton_blanc',
    ('gobelet', '12oz'): 'gobelet_carton_blanc',
    ('gobelet', 'blanc'): 'gobelet_carton_blanc',
    ('gobelet', 'jetable'): 'gobelet_jetable',
    ('gobelet', 'jetables'): 'gobelet_jetable',
    ('fourreau', 'de', 'telephone'): 'fourreau_de_telephone',
    ('fourreau', 'telephone'): 'fourreau_de_telephone',
    ('fourreau', 'de', 'portable'): 'fourreau_de_telephone',
    ('fourreau', 'portable'): 'fourreau_de_telephone',
    ('foureau', 'de', 'telephone'): 'fourreau_de_telephone',
    ('foureau', 'telephone'): 'fourreau_de_telephone',
    ('foureaux', 'de', 'telephone'): 'fourreau_de_telephone',
    ('foureaux', 'telephone'): 'fourreau_de_telephone',
    ('etui', 'de', 'telephone'): 'fourreau_de_telephone',
    ('etui', 'telephone'): 'fourreau_de_telephone',
    ('etui', 'de', 'portable'): 'fourreau_de_telephone',
    ('etui', 'portable'): 'fourreau_de_telephone',
    ('coque', 'android'): 'coque_android',
    ('coque', 'androide'): 'coque_android',
    ('coque', 'androides'): 'coque_android',
    ('coque', 'androids'): 'coque_android',
    ('coque', 'telephone'): 'coque_android',
    ('coque', 'de', 'telephone'): 'coque_android',
    ('coque', 'de', 'telephone', 'android'): 'coque_android',
    ('coque', 'pour', 'android'): 'coque_android',
    ('protege', 'android'): 'coque_android',
    ('protege', 'androide'): 'coque_android',
    ('protege', 'des', 'androides'): 'coque_android',
    ('protege', 'des', 'androids'): 'coque_android',
    ('protege', 'telephone'): 'coque_android',
    ('protege', 'de', 'telephone'): 'coque_android',
    ('frigo',): 'frigo',
    ('lave', 'linge'): 'lave_linge',
    ('four',): 'four',
    ('micro', 'ondes'): 'micro_ondes',
    ('hotte',): 'hotte',
    ('radiateur',): 'radiateur',
    ('aspirateur',): 'aspirateur',
    ('fer', 'a', 'repasser'): 'fer_a_repasser',
    ('oiseau',): 'oiseau',
    ('maison',): 'maison',
    ('livre',): 'livre',
    ('stylo',): 'stylo',
    ('chat',): 'chat',
    ('chien',): 'chien',
    ('poisson',): 'poisson',
    ('lave', 'vaisselle'): 'lave_vaisselle',
    ('grill',): 'grill',
    ('frittoir',): 'frittoir',
    ('friteuse',): 'frittoir',
    ('friteuse', 'electrique'): 'frittoir',
    ('petrin',): 'petrin',
    ('ski',): 'ski',
}


def _sans_accents(texte):
    t = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def reconnaitre(texte):
    """(clé_objet, paramètres) si la description correspond à un objet du catalogue, sinon None."""
    mots = re.findall(r"[a-z0-9]+", _sans_accents(texte))
    ens = set(mots)
    objet = None
    mots0 = _sans_accents(texte).strip().split()
    if len(mots0) == 1 and mots0[0] in ("de", "des"):
        return "des", {}
    if len(mots0) == 2 and mots0[0] in ("un", "une", "le", "la", "les", "ce", "cet", "cette",
                                         "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses") \
            and mots0[1] in ("de", "des"):
        return "des", {}
    for expression, cle in EXPRESSIONS.items():
        n = len(expression)
        if any(tuple(mots[i:i + n]) == expression for i in range(len(mots) - n + 1)):
            objet = cle
            break
    for i, m in enumerate(mots):
        if objet:
            break
        suivant = mots[i + 1] if i + 1 < len(mots) else ""
        if m == "coffre" and "fort" in ens:
            objet = "coffre_fort"
        elif m in ("fauteuil", "fauteuils") and ({"inclinable", "inclinables", "relax"} & ens):
            objet = "fauteuil_inclinable"
        elif m in ("tabouret", "tabourets") and ({"bas", "basse"} & ens):
            objet = "tabouret_bas"
        elif m == "grille" and "pain" in ens:
            objet = "grille_pain"
        elif m == "lampe" and "bureau" in ens:
            objet = "lampe_bureau"
        elif m in ("ours", "nounours"):
            objet = "ours_en_peluche"
        elif m == "voiture" and ({"jouet", "jouets", "miniature"} & ens):
            objet = "voiture_jouet"
        elif m in ("train", "trains"):
            objet = "train_jouet"
        elif m in ("avion", "avions"):
            objet = "avion_jouet"
        elif m in ("bateau", "bateaux"):
            objet = "bateau_jouet"
        elif m in ("de", "des") and ({"jouer", "couler", "faces"} & ens):
            objet = "des"
        elif m == "assiette" and "creuse" in ens:
            objet = "assiette_creuse"
        elif m == "canape" and "angle" in ens:
            objet = "canape_angle"
        elif m == "canape" and ("2" in ens or "deux" in ens):
            objet = "canape_2_places"
        elif m == "canape" and ("3" in ens or "trois" in ens):
            objet = "canape_3_places"
        elif m in ("chaise", "chaises") and "longue" in ens:
            objet = "chaise_longue"
        elif m == "chaise" and "haute" in ens:
            objet = "chaise_haute"
        elif m == "chaise" and "pliable" in ens:
            objet = "chaise_pliable"
        elif m in ("chaise", "chaises", "fauteuil", "fauteuils") and "bureau" in ens:
            objet = "chaise_bureau"
        elif m == "bureau" and "angle" in ens:
            objet = "bureau_angle"
        elif m == "bureau" and "debout" in ens:
            objet = "bureau_debout"
        elif m == "lit" and "double" in ens:
            objet = "lit_double"
        elif m == "lit" and ("superpose" in ens or "superposes" in ens):
            objet = "lit_superpose"
        elif m == "table" and "langer" in ens:
            objet = "table_a_langer"
        elif m == "table" and ("nuit" in ens or "chevet" in ens):
            objet = "chevet"
        elif m == "table" and suivant == "basse":
            objet = "table_basse"
        elif m == "meuble" and ({"tv", "television", "tele"} & ens):
            objet = "meuble_tv"
        elif m == "meuble" and ({"chaussure", "chaussures"} & ens):
            objet = "meuble_chaussures"
        elif m == "meuble" and "vasque" in ens:
            objet = "meuble_vasque"
        elif m == "meuble":
            objet = "meuble_tv"
        elif m == "sac" and "dos" in ens:
            objet = "sac_a_dos"
        elif m == "sac" and ({"main", "femme"} & ens):
            objet = "sac_a_main"
        elif m == "sac":
            objet = "sac_a_main"
        elif m == "pot" and ({"confiture", "confitures"} & ens):
            objet = "pot_confiture"
        elif m == "pot":
            objet = "pot_de_fleur"
        elif m == "boite" and ({"conserve", "conserves"} & ens):
            objet = "boite_conserves"
        elif m == "caisse" and ({"outil", "outils"} & ens):
            objet = "caisse_a_outils"
        elif m == "verre" and "pied" in ens:
            objet = "verre_a_pied"
        elif m == "balance" and "cuisine" in ens:
            objet = "balance_cuisine"
        elif m == "rouleau" and ({"patisserie", "patisseries"} & ens):
            objet = "rouleau_a_patisserie"
        elif m == "brosse" and ({"dent", "dents"} & ens):
            objet = "brosse_a_dents"
        elif m == "de" and ({"jouer", "couler"} & ens):
            objet = "des"
        elif m == "lampe" and ("pied" in ens or "sol" in ens):
            objet = "lampadaire"
        elif m in ("robot", "robots", "robotique", "bras") and ("bras" in ens and ("robot" in ens or "robotique" in ens)):
            objet = "bras_robot"
        elif m in ("robot", "robots") and ({"roue", "roues", "mobile"} & ens):
            objet = "robot_roues"
        elif m in MOTS:
            objet = MOTS[m]
        if objet:
            break
    if objet is None:
        return None

    p = {}
    if {"rond", "ronde", "ronds", "rondes", "circulaire"} & ens:
        p["rond"] = True
    if {"carre", "carree", "carres", "carrees"} & ens:
        p["carre"] = True
    if {"haut", "haute", "grand", "grande", "grands", "grandes", "long", "longue"} & ens:
        p["hauteur"] = 1.25
    if {"petit", "petite", "petits", "petites", "court", "courte", "bas"} & ens:
        p["hauteur"] = 0.8
    if {"large", "larges"} & ens:
        p["largeur"] = 1.25
    if {"etroit", "etroite", "fin", "fine"} & ens:
        p["largeur"] = 0.8
    if {"elance", "elancee", "elances", "elancees"} & ens:
        p["elance"] = True
    if {"accoudoir", "accoudoirs"} & ens:
        p["accoudoirs"] = True
    nombres = {"trois": 3, "3": 3, "quatre": 4, "4": 4}
    for i, m in enumerate(mots):
        if m in ("pied", "pieds") and i > 0 and mots[i - 1] in nombres:
            p["pieds"] = nombres[mots[i - 1]]
    if objet == "tabouret" and ("bar" in ens or "haut" in ens):
        p["bar"] = True
        p.pop("hauteur", None) if "haut" in ens else None
    return objet, p


def alleger(mesh):
    """
    Réduit le nombre de faces (les surfaces planes sont inutilement subdivisées par le marching
    cubes) par décimation quadrique, SANS jamais perdre l'étanchéité : on garde le résultat
    seulement s'il reste fermé et valide, avec un repli plus doux, sinon le maillage d'origine.
    Nécessite le paquet facultatif « fast-simplification ».
    """
    try:
        import fast_simplification  # noqa: F401
    except ImportError:
        return mesh
    from scipy.spatial import cKDTree

    n = len(mesh.faces)
    couleurs = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float64)
    for ratio in (0.3, 0.5):
        # Plancher élevé : sous ~12 000 faces, les petits cylindres (bras, pieds) deviennent grumeleux.
        cible = max(int(n * ratio), 12000)
        if cible >= n:
            continue
        try:
            leger = mesh.simplify_quadric_decimation(face_count=cible)
        except Exception:  # noqa: BLE001
            continue
        if not (leger.is_watertight and leger.is_volume and len(leger.split(only_watertight=False)) == 1):
            continue
        d, idx = cKDTree(np.asarray(mesh.vertices)).query(np.asarray(leger.vertices), k=3)
        w = 1.0 / (d + 1e-9)
        w /= w.sum(axis=1, keepdims=True)
        c = (couleurs[idx] * w[..., None]).sum(axis=1)
        rgba = np.concatenate([np.round(c), np.full((len(c), 1), 255)], axis=1).astype(np.uint8)
        return trimesh.Trimesh(vertices=leger.vertices, faces=leger.faces, vertex_colors=rgba, process=False)
    return mesh


def construire(cle, params=None, resolution=128):
    """Maillage fermé (trimesh, z haut, mètres) avec couleurs par pièce."""
    fabrique, _ = OBJETS[cle]
    parts, k, (lo, hi) = fabrique(params or {})
    marge = 0.04 * max(np.subtract(hi, lo))
    lo, hi = np.array(lo, dtype=np.float64) - marge, np.array(hi, dtype=np.float64) + marge
    pas = float(max(hi - lo)) / int(resolution)
    lo = lo - 0.3719 * pas            # décale la grille : aucune face d'objet pile sur un plan de la grille
    n = np.ceil((hi - lo) / pas).astype(int) + 2
    X, Y, Z = np.meshgrid(*(lo[i] + pas * np.arange(n[i], dtype=np.float32) for i in range(3)),
                          indexing="ij", sparse=True)
    champs = [f for _, _, f in parts]
    champ = np.asarray(union_lisse(champs, k)(X, Y, Z), dtype=np.float32)
    champ[0], champ[-1] = np.maximum(champ[0], pas), np.maximum(champ[-1], pas)       # bord toujours « dehors »
    champ[:, 0], champ[:, -1] = np.maximum(champ[:, 0], pas), np.maximum(champ[:, -1], pas)
    champ[:, :, 0], champ[:, :, -1] = np.maximum(champ[:, :, 0], pas), np.maximum(champ[:, :, -1], pas)

    verts, faces, _, _ = marching_cubes(champ, level=0.0, spacing=(pas, pas, pas))
    verts = verts + lo

    # Couleur de chaque sommet = pièce la plus proche.
    dist = np.stack([f(verts[:, 0], verts[:, 1], verts[:, 2]) for f in champs])
    palette = np.array([c for _, c, _ in parts])
    rgb = palette[np.argmin(dist, axis=0)]
    rgba = np.concatenate([np.round(rgb * 255), np.full((len(rgb), 1), 255)], axis=1).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=rgba, process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    morceaux = mesh.split(only_watertight=False)
    if len(morceaux) > 1:             # filet de sécurité : jamais d'éclat flottant
        gros = max(len(m.faces) for m in morceaux)
        mesh = trimesh.util.concatenate([m for m in morceaux if len(m.faces) >= 0.01 * gros])
    if mesh.volume < 0:
        mesh.invert()
    return alleger(mesh)


def generer(texte, resolution=128):
    """(maillage, clé, paramètres) ; KeyError si l'objet n'est pas dans le catalogue."""
    trouve = reconnaitre(texte)
    if trouve is None:
        raise KeyError("Objet hors catalogue")
    cle, params = trouve
    return construire(cle, params, resolution), cle, params


def libelle(cle):
    return OBJETS[cle][1]


def generique(resolution=128):
    """Forme neutre (socle + sphère) pour un objet hors catalogue en mode démonstration."""
    parts = [("socle", METAL, cylindre((0, 0, 0.03), 0.16, 0.03, 0.012)),
             ("sphère", ORANGE, sphere((0, 0, 0.21), 0.17))]
    lo, hi = (-0.17, -0.17, 0), (0.17, 0.17, 0.38)
    marge = 0.04 * 0.38
    lo, hi = np.array(lo) - marge, np.array(hi) + marge
    pas = float(max(hi - lo)) / int(resolution)
    lo = lo - 0.3719 * pas
    n = np.ceil((hi - lo) / pas).astype(int) + 2
    X, Y, Z = np.meshgrid(*(lo[i] + pas * np.arange(n[i], dtype=np.float32) for i in range(3)), indexing="ij", sparse=True)
    champ = np.asarray(union_lisse([f for _, _, f in parts], 0.02)(X, Y, Z), dtype=np.float32)
    for ax in range(3):
        idx = [slice(None)] * 3
        for bord in (0, -1):
            idx[ax] = bord
            champ[tuple(idx)] = np.maximum(champ[tuple(idx)], pas)
    verts, faces, _, _ = marching_cubes(champ, level=0.0, spacing=(pas, pas, pas))
    verts = verts + lo
    dist = np.stack([f(verts[:, 0], verts[:, 1], verts[:, 2]) for _, _, f in parts])
    rgb = np.array([c for _, c, _ in parts])[np.argmin(dist, axis=0)]
    rgba = np.concatenate([np.round(rgb * 255), np.full((len(rgb), 1), 255)], axis=1).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=rgba, process=True)
    if mesh.volume < 0:
        mesh.invert()
    return mesh
