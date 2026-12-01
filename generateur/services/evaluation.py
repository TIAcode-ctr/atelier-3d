"""
Mesures du module 6 du notebook : distance de Chamfer, CLIP-score, comparaison
initial / adapté. Les fonctions numériques n'ont besoin ni de GPU ni de torch.

Les résultats restent exploratoires : petit échantillon, et la validation a servi à
choisir le checkpoint (un ensemble de test indépendant serait nécessaire).
"""
import statistics
from io import BytesIO

import numpy as np
from scipy.spatial import cKDTree


def normaliser_xyz(points):
    """Centre le nuage et ramène sa plus grande dimension à 1 (compare les FORMES, pas les mm)."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("On attend un tableau de coordonnées (N, 3).")
    points = points - (points.max(axis=0) + points.min(axis=0)) / 2
    taille = np.ptp(points, axis=0).max()
    if taille <= 1e-8:
        raise ValueError("Nuage trop petit ou sans étendue mesurable.")
    return points / taille


def distance_chamfer(xyz_a, xyz_b):
    """Moyenne des distances au carré dans les deux sens, après normalisation. Plus petit = mieux."""
    a, b = normaliser_xyz(xyz_a), normaliser_xyz(xyz_b)
    d_ab = cKDTree(b).query(a, k=1)[0]
    d_ba = cKDTree(a).query(b, k=1)[0]
    return float(np.mean(d_ab ** 2) + np.mean(d_ba ** 2))


def vues_xyz(xyz, rgb=None):
    """Trois vues orthographiques sur fond blanc (pour CLIP). Retourne des images PIL."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    xyz = normaliser_xyz(xyz)
    couleurs = None
    if rgb is not None:
        rgb = np.asarray(rgb, dtype=np.float32)
        couleurs = np.clip(rgb / (255 if rgb.max() > 1 else 1), 0, 1)
    images = []
    for elev, azim in [(20, 40), (20, 160), (70, 280)]:
        fig = plt.figure(figsize=(3, 3), dpi=100, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], projection="3d")
        ax.set_proj_type("ortho")
        ax.set_box_aspect((1, 1, 1))
        ax.scatter(*xyz.T, c=couleurs, s=3, depthshade=False)
        ax.set(xlim=(-.55, .55), ylim=(-.55, .55), zlim=(-.55, .55))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        tampon = BytesIO()
        fig.savefig(tampon, format="png")
        plt.close(fig)
        tampon.seek(0)
        images.append(Image.open(tampon).convert("RGB"))
    return images


class ScoreClip:
    """Cosinus moyen entre le texte et trois vues du nuage (−1 à 1, plus grand = mieux)."""

    def __init__(self, nom="openai/clip-vit-base-patch32"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.modele = CLIPModel.from_pretrained(nom).eval()   # processeur : ne concurrence pas le GPU
        self.processeur = CLIPProcessor.from_pretrained(nom)

    def __call__(self, texte, xyz, rgb=None):
        entree = self.processeur(text=[texte], images=vues_xyz(xyz, rgb), return_tensors="pt",
                                 padding=True, truncation=True)
        with self.torch.inference_mode():
            sortie = self.modele(**entree)
            cos = self.torch.nn.functional.cosine_similarity(
                sortie.image_embeds, sortie.text_embeds.expand_as(sortie.image_embeds), dim=-1)
        return float(cos.mean())


def resume_par_version(lignes, mesures=("chamfer", "clip_cosinus")):
    """Moyenne, écart-type et effectif par version (initial / adapte)."""
    sortie = {}
    for version in sorted({l["version"] for l in lignes}):
        sortie[version] = {}
        for m in mesures:
            vals = [l[m] for l in lignes if l["version"] == version and l.get(m) is not None]
            if vals:
                sortie[version][m] = {
                    "moyenne": statistics.fmean(vals),
                    "ecart_type": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                    "n": len(vals),
                }
    return sortie


def victoires_adapte(lignes, mesure="chamfer", plus_petit_est_mieux=True):
    """Compare l'adapté à l'initial, apparié par (objet, graine). Retourne (victoires, total)."""
    index = {(l["uid"], l["graine"], l["version"]): l.get(mesure) for l in lignes}
    paires = [(index[(u, g, "initial")], index[(u, g, "adapte")])
              for (u, g, v) in index if v == "initial" and (u, g, "adapte") in index
              and index[(u, g, "initial")] is not None and index[(u, g, "adapte")] is not None]
    gagne = sum((a < i) if plus_petit_est_mieux else (a > i) for i, a in paires)
    return gagne, len(paires)
