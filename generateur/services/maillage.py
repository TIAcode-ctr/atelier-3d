"""
Reconstruction, contrôle et export des objets 3D.

Repères
-------
* « natif » : celui de Point-E (axe haut réglable, z par défaut) ;
* « canonique » : z vers le haut, en millimètres, posé sur z = 0 : c'est le repère de
  l'impression 3D (STL) et de la robotique (URDF) ;
* « visualiseur » : y vers le haut, en mètres : c'est celui de three.js et du GLB.
"""
import json
import os
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from django.conf import settings

from . import couleurs

# --- Repères ---------------------------------------------------------------------
def vers_z_haut(coords, axe=None):
    """Repère natif → z vers le haut (identité si Point-E est déjà en z haut)."""
    c = np.asarray(coords, dtype=np.float64)
    axe = (axe or settings.TEXTE3D["AXE_HAUT"]).lower()
    if axe == "y":
        return np.stack([c[:, 0], -c[:, 2], c[:, 1]], axis=1)
    return c


def z_vers_y(coords):
    """z vers le haut → y vers le haut : (x, y, z) → (x, z, -y), une rotation propre."""
    c = np.asarray(coords, dtype=np.float64)
    return np.stack([c[:, 0], c[:, 2], -c[:, 1]], axis=1)


def vers_y_haut(coords, axe=None):
    return z_vers_y(vers_z_haut(coords, axe))


def _rgba(couleurs01):
    rgb = np.clip(np.asarray(couleurs01, dtype=np.float32), 0, 1)
    rgb = np.round(rgb * 255).astype(np.uint8)
    return np.concatenate([rgb, np.full((len(rgb), 1), 255, dtype=np.uint8)], axis=1)


def couleurs_sommets(mesh):
    """Couleurs des sommets en flottants 0-1 (None si le maillage n'en a pas)."""
    c = _couleurs_mesh(mesh)
    return None if c is None else np.asarray(c, dtype=np.float64)[:, :3] / 255.0


def colorer(mode, hex_perso, texte, xyz, rgb, mesh=None, exact=False):
    """
    Applique un mode de couleur (voir couleurs.py) au nuage et, s'il existe, au maillage.
    Retourne (rgb_nuage, maillage_colore | None, mode_effectif, note).
    """
    if mesh is None:
        rgb_nuage, _, mode_eff, note = couleurs.appliquer(mode, hex_perso, texte, xyz, rgb, exact=exact)
        return rgb_nuage, None, mode_eff, note
    sommets, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    modele = couleurs_sommets(mesh)
    if modele is None:    # pas de couleurs prédites : on les prend dans le nuage
        modele = couleurs.transferer_depuis_nuage(sommets, xyz, rgb)
    rgb_nuage, rgb_surface, mode_eff, note = couleurs.appliquer(
        mode, hex_perso, texte, xyz, rgb, sommets, faces, modele,
        melange=settings.TEXTE3D.get("COULEURS_MELANGE", 0.5), exact=exact)
    colore = trimesh.Trimesh(vertices=sommets, faces=faces, vertex_colors=_rgba(rgb_surface), process=False)
    return rgb_nuage, colore, mode_eff, note


def sauver_source(dossier, xyz, rgb, mesh, axe, reparer=True, exact=False):
    """
    Données sources, AVANT toute retouche de couleur : permettent de recolorer plus tard sans
    relancer Point-E. Non incluses dans le ZIP.
    """
    dossier.mkdir(parents=True, exist_ok=True)
    vide = np.zeros((0, 3))
    verts, faces, mrgb = vide, np.zeros((0, 3), dtype=np.int64), vide
    if mesh is not None:
        verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        mrgb = couleurs_sommets(mesh)
        mrgb = vide if mrgb is None else mrgb
    np.savez_compressed(dossier / "source.npz", xyz=np.asarray(xyz), rgb=np.asarray(rgb), verts=verts,
                        faces=faces, mrgb=mrgb, axe=str(axe or settings.TEXTE3D["AXE_HAUT"]), reparer=bool(reparer),
                        exact=bool(exact))


def charger_source(dossier):
    """Relit source.npz → (xyz, rgb, mesh_brut | None, axe, reparer, exact). FileNotFoundError si absent."""
    d = np.load(dossier / "source.npz", allow_pickle=False)
    mesh = None
    if d["faces"].size:
        mesh = trimesh.Trimesh(vertices=d["verts"], faces=d["faces"],
                               vertex_colors=_rgba(d["mrgb"]) if d["mrgb"].size else None, process=False)
    exact = bool(d["exact"]) if "exact" in d.files else False      # anciennes sources : lissage habituel
    return d["xyz"], d["rgb"], mesh, str(d["axe"]), bool(d["reparer"]), exact


def _couleurs_mesh(mesh):
    try:
        if mesh.visual.kind == "vertex":
            return np.asarray(mesh.visual.vertex_colors)
    except Exception:  # noqa: BLE001
        pass
    return None


def _refaire(mesh, vertices):
    """Copie du maillage avec de nouveaux sommets (couleurs conservées)."""
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(mesh.faces),
                           vertex_colors=_couleurs_mesh(mesh), process=False)


# --- Reconstruction ----------------------------------------------------------------
def surface_depuis_sdf(verts, faces, couleurs01):
    """
    Sortie brute du marching cubes (modèle SDF de Point-E) → surface propre :
    soudure des sommets, suppression des éclats flottants, lissage de Taubin.
    """
    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces),
                           vertex_colors=_rgba(couleurs01), process=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    morceaux = mesh.split(only_watertight=False)
    if len(morceaux) > 1:
        plus_grand = max(len(m.faces) for m in morceaux)
        # Seuil bas (2 %) : on retire les éclats, pas les pieds fins.
        mesh = trimesh.util.concatenate([m for m in morceaux if len(m.faces) >= 0.02 * plus_grand])
    if len(mesh.faces) == 0:
        raise ValueError("Surface vide après nettoyage.")

    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=10)
    return mesh


def surface_poisson(xyz, rgb, profondeur=7):
    """
    Reconstruction de Poisson (Open3D, processeur) : méthode du module 6.11.
    Filtrage statistique, normales orientées, Poisson, retrait des zones peu
    soutenues, plus grande composante. Peut supprimer des détails ou en inventer.
    """
    import open3d as o3d  # dépendance facultative

    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0, 1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Nuage invalide ou non fini")
    # Doublons exacts retirés, couleurs conservées.
    xyz, idx = np.unique(xyz, axis=0, return_index=True)
    rgb = rgb[idx]
    if len(xyz) < 30:
        raise ValueError("Nuage insuffisant (moins de 30 points)")

    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    p.colors = o3d.utility.Vector3dVector(rgb)
    p, _ = p.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if len(p.points) < 30:
        raise ValueError("Trop peu de points après filtrage")

    p.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=20))
    p.orient_normals_consistent_tangent_plane(15)
    surface, densites = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        p, depth=int(profondeur), n_threads=max(1, min(4, os.cpu_count() or 1)))

    # Retire seulement les régions très faiblement soutenues. Pas de recadrage : il perçait des
    # trous là où Poisson « ponte » une zone manquante (c'est justement ce qu'on veut garder).
    surface.remove_vertices_by_mask(np.asarray(densites) < np.quantile(densites, 0.01))
    surface.remove_degenerate_triangles()
    surface.remove_duplicated_triangles()
    surface.remove_unreferenced_vertices()

    couleurs = np.asarray(surface.vertex_colors) if surface.has_vertex_colors() else None
    mesh = trimesh.Trimesh(vertices=np.asarray(surface.vertices), faces=np.asarray(surface.triangles),
                           vertex_colors=_rgba(couleurs) if couleurs is not None and len(couleurs) else None,
                           process=True)
    if not len(mesh.faces) or max(mesh.extents) <= 0:
        raise ValueError("Reconstruction vide")
    return max(mesh.split(only_watertight=False), key=lambda m: m.area)


def canoniser_mm(mesh_natif, taille_mm, axe=None, reparer=True):
    """Mise à l'échelle (plus grande dimension = taille_mm), z haut, posé sur z = 0."""
    m = _refaire(mesh_natif, vers_z_haut(mesh_natif.vertices, axe))
    etendue = float(max(m.extents))
    if etendue <= 0:
        raise ValueError("Objet sans étendue mesurable")
    m.apply_scale(float(taille_mm) / etendue)
    m.apply_translation([-m.centroid[0], -m.centroid[1], -m.bounds[0, 2]])
    # Réparations légères (échecs tolérés : on garde le maillage tel quel). Inutiles pour
    # des formes déjà bien orientées, et nuisibles si les triangles ne sont pas soudés.
    for reparation in ((trimesh.repair.fill_holes, trimesh.repair.fix_normals) if reparer else ()):
        try:
            reparation(m)
        except Exception:  # noqa: BLE001
            pass
    return m


def diagnostic(mesh):
    """Contrôles du module 6.11. Un volume fermé n'est qu'un prérequis, pas une garantie."""
    d = {
        "sommets": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "ferme": bool(mesh.is_watertight),
        "volume_valide": bool(mesh.is_volume),
        "dimensions_mm": [round(float(v), 2) for v in mesh.extents],
    }
    if d["volume_valide"]:
        d["volume_mm3"] = round(float(mesh.volume), 1)
    return d


# --- Exports ------------------------------------------------------------------------------
def _ecrire_urdf(chemin, mesh_m):
    robot = ET.Element("robot", name="objet_demo")
    lien = ET.SubElement(robot, "link", name="objet")
    visuel = ET.SubElement(lien, "visual")
    ET.SubElement(ET.SubElement(visuel, "geometry"), "mesh", filename="objet_m.stl")
    collision = ET.SubElement(lien, "collision")
    ET.SubElement(collision, "origin", xyz=" ".join(f"{v:.6f}" for v in mesh_m.bounds.mean(axis=0)))
    ET.SubElement(ET.SubElement(collision, "geometry"), "box",
                  size=" ".join(f"{v:.6f}" for v in mesh_m.extents))
    ET.ElementTree(robot).write(chemin, encoding="utf-8", xml_declaration=True)


def exporter_tout(dossier: Path, xyz, rgb, mesh_mm, rapport, axe=None):
    """
    Écrit tous les fichiers de la génération et retourne (nb_points, nb_faces).

    nuage.npz   coordonnées brutes (repère natif) ;   nuage.ply   nuage, y haut
    objet.ply   ce que lit le visualiseur (y haut, mètres)
    objet.glb   GLB en mètres, y haut ;   objet_mm.stl / objet_m.stl   STL, z haut
    objet.urdf  collision approchée par une boîte ;   rapport.json   paramètres et contrôles
    export.zip  tout ce qui précède
    """
    dossier.mkdir(parents=True, exist_ok=True)
    xyz, rgb = np.asarray(xyz), np.asarray(rgb)
    np.savez_compressed(dossier / "nuage.npz", xyz=xyz, rgb=rgb)
    nuage = trimesh.PointCloud(vertices=vers_y_haut(xyz, axe), colors=_rgba(rgb))
    nuage.export(str(dossier / "nuage.ply"), file_type="ply")

    if mesh_mm is None:
        nuage.export(str(dossier / "objet.ply"), file_type="ply")
        nb_points, nb_faces = len(xyz), 0
    else:
        mesh_m = _refaire(mesh_mm, np.asarray(mesh_mm.vertices) * 0.001)      # mètres, z haut
        mesh_mm.export(str(dossier / "objet_mm.stl"))
        mesh_m.export(str(dossier / "objet_m.stl"))
        _ecrire_urdf(dossier / "objet.urdf", mesh_m)
        mesh_vue = _refaire(mesh_m, z_vers_y(mesh_m.vertices))               # mètres, y haut
        mesh_vue.export(str(dossier / "objet.glb"), file_type="glb")
        mesh_vue.export(str(dossier / "objet.ply"), file_type="ply")
        nb_points, nb_faces = len(mesh_mm.vertices), len(mesh_mm.faces)

    (dossier / "rapport.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(dossier / "export.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dossier.iterdir()):
            if f.name not in ("export.zip", "source.npz"):
                z.write(f, f.name)
    return nb_points, nb_faces
