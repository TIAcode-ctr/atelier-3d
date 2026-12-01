"""
Fermeture des trous : transforme une surface imparfaite (trous, fentes, parties manquantes)
en un solide FERMÉ et lisse.

Principe : la surface et le nuage de points sont posés dans une grille de voxels ; une
dilatation referme les fentes plus étroites que quelques voxels, le remplissage comble
l'intérieur, puis le marching cubes extrait une surface continue. Une surface issue d'un
champ de voxels entouré de vide est fermée par construction.

Limite honnête : on ne peut pas inventer ce que le modèle n'a pas généré. Un trou plus large
que le rayon de fermeture reste un creux ; on ne comble que ce qui est enclos ou étroit.
"""
import numpy as np
import scipy.ndimage as ndi
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


def _echantillons(mesh, xyz):
    pts = [trimesh.sample.sample_surface(mesh, 150_000)[0]] if len(mesh.faces) else []
    if xyz is not None and len(xyz):
        pts.append(np.asarray(xyz, dtype=np.float64))
    return np.concatenate(pts)


def _transferer_couleurs(nouveaux, sources, couleurs, k=6):
    d, idx = cKDTree(sources).query(nouveaux, k=k)
    w = 1.0 / (d + 1e-9)
    w /= w.sum(axis=1, keepdims=True)
    return (couleurs[idx] * w[..., None]).sum(axis=1)


def fermer_surface(mesh, xyz=None, rgb=None, resolution=96, rayon=2, lissage=1.0, iterations_taubin=6):
    """
    Retourne un trimesh.Trimesh fermé (is_watertight) dans le même repère que l'entrée,
    avec des couleurs de sommets transférées depuis le maillage et le nuage d'origine.
    """
    points = _echantillons(mesh, xyz)
    if len(points) < 50:
        raise ValueError("Pas assez de matière pour refermer la surface.")
    bas, haut = points.min(axis=0), points.max(axis=0)
    centre, etendue = (bas + haut) / 2, float((haut - bas).max())
    if etendue <= 0:
        raise ValueError("Objet sans étendue.")

    n, marge = int(resolution), 6 + int(rayon)
    pas = etendue / (n - 2 * marge)
    origine = centre - pas * n / 2
    idx = np.clip(np.floor((points - origine) / pas).astype(int), 0, n - 1)
    vol = np.zeros((n, n, n), dtype=bool)
    vol[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    croix = ndi.generate_binary_structure(3, 1)
    vol = ndi.binary_dilation(vol, structure=croix, iterations=int(rayon))   # referme les fentes
    vol = ndi.binary_fill_holes(vol)                                          # comble l'intérieur
    if rayon > 1:                                                             # reprend l'épaisseur gagnée
        vol = ndi.binary_erosion(vol, structure=croix, iterations=int(rayon) - 1)

    champ = ndi.gaussian_filter(vol.astype(np.float32), sigma=lissage)
    sommets, faces, _, _ = marching_cubes(champ, level=0.5)
    sommets = origine + (sommets + 0.5) * pas

    neuf = trimesh.Trimesh(vertices=sommets, faces=faces, process=True)
    morceaux = neuf.split(only_watertight=False)
    if len(morceaux) > 1:   # écarte les îlots minuscules
        gros = max(abs(m.volume) for m in morceaux)
        neuf = trimesh.util.concatenate([m for m in morceaux if abs(m.volume) >= 0.02 * gros])
    if neuf.volume < 0:
        neuf.invert()
    if iterations_taubin:
        trimesh.smoothing.filter_taubin(neuf, lamb=0.5, nu=-0.53, iterations=iterations_taubin)

    # Couleurs : depuis les sommets colorés du maillage d'origine et depuis le nuage.
    srcs, cols = [], []
    if mesh.visual.kind == "vertex" and len(mesh.vertices):
        srcs.append(np.asarray(mesh.vertices))
        cols.append(np.asarray(mesh.visual.vertex_colors)[:, :3] / 255.0)
    if xyz is not None and rgb is not None and len(xyz):
        srcs.append(np.asarray(xyz, dtype=np.float64))
        cols.append(np.clip(np.asarray(rgb, dtype=np.float64), 0, 1))
    if srcs:
        c = _transferer_couleurs(np.asarray(neuf.vertices), np.concatenate(srcs), np.concatenate(cols))
        rgba = np.concatenate([np.round(c * 255), np.full((len(c), 1), 255)], axis=1).astype(np.uint8)
        neuf = trimesh.Trimesh(vertices=neuf.vertices, faces=neuf.faces, vertex_colors=rgba, process=False)
    return neuf
