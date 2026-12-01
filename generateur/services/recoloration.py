"""Recoloration d'un objet déjà généré : quasi instantanée, sans relancer Point-E."""
import json
import threading

from django.db.models import F
from django.utils import timezone

from ..models import Generation
from . import maillage

_verrou = threading.Lock()


def recolorer_generation(g, mode, hex_perso):
    """
    Recalcule les couleurs à partir de source.npz et réécrit tous les fichiers (PLY, GLB, ZIP…).
    Lève FileNotFoundError si la création est antérieure à cette fonction, ValueError si la couleur est invalide.
    """
    with _verrou:
        xyz, rgb, mesh_brut, axe, reparer, exact = maillage.charger_source(g.dossier)
        nuage_rgb, mesh_colore, mode_eff, note = maillage.colorer(mode, hex_perso, g.texte, xyz, rgb, mesh_brut,
                                                                  exact=exact)
        mesh_mm = None
        if mesh_colore is not None:
            mesh_mm = maillage.canoniser_mm(mesh_colore, g.taille_mm, axe=axe, reparer=reparer)

        chemin = g.dossier / "rapport.json"
        rapport = json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}
        rapport["couleur"] = {"mode_demande": mode, "mode_applique": mode_eff,
                              "teinte": hex_perso or None, "note": note,
                              "modifiee_le": timezone.now().isoformat(timespec="seconds")}
        maillage.exporter_tout(g.dossier, xyz, nuage_rgb, mesh_mm, rapport, axe=axe)

        Generation.objects.filter(pk=g.pk).update(
            couleur_mode=mode_eff, couleur_hex=hex_perso if mode_eff == "perso" else "",
            note_couleur=note, version_fichiers=F("version_fichiers") + 1)
