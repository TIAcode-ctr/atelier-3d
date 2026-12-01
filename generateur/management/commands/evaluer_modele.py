import csv
import json
from pathlib import Path

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = (
        "Compare le modèle Point-E d'origine et le modèle ajusté (module 6 du notebook) : "
        "distance de Chamfer et, en option, CLIP-score, sur les objets de validation."
    )

    def add_arguments(self, parser):
        parser.add_argument("--dossier", default=str(settings.TEXTE3D["ATELIER_DIR"]),
                            help="Dossier du notebook (manifest.json, donnees.npz, checkpoint).")
        parser.add_argument("--checkpoint", default=None, help="Chemin du checkpoint (défaut : dans --dossier).")
        parser.add_argument("--graines", type=int, nargs="+", default=[11, 29])
        parser.add_argument("--max-objets", type=int, default=0, help="Limiter le nombre d'objets (0 = tous).")
        parser.add_argument("--sans-clip", action="store_true", help="Ne pas calculer le CLIP-score.")
        parser.add_argument("--sortie", default="evaluation", help="Dossier des fichiers CSV.")

    def handle(self, *args, **o):
        from generateur.services import evaluation, pointe

        dossier = Path(o["dossier"])
        chemin_ckpt = Path(o["checkpoint"] or dossier / "point_e_meilleur_ajustement.pt")
        for f in (dossier / "manifest.json", dossier / "donnees.npz", chemin_ckpt):
            if not f.exists():
                raise CommandError(f"Fichier manquant : {f}. Exécutez d'abord le module 5 du notebook.")

        manifeste = json.loads((dossier / "manifest.json").read_text(encoding="utf-8"))
        donnees = np.load(dossier / "donnees.npz")
        objets = manifeste["validation"][: o["max_objets"] or None]
        if not objets:
            raise CommandError("Aucun objet de validation dans le manifeste.")

        moteur = pointe.obtenir_moteur()
        clip = None if o["sans_clip"] else evaluation.ScoreClip()
        lignes = []
        for obj in objets:
            reference = np.asarray(donnees[obj["uid"]][:3, :].T, dtype=np.float32)
            for graine in o["graines"]:
                for version in ("initial", "adapte"):
                    self.stdout.write(f"{obj['uid'][:8]} graine {graine} {version}…")
                    # Mêmes réglages que le notebook : 1 024 points, guidance 3, 64 pas.
                    xyz, rgb = moteur.generer_nuage(obj["texte"], 3.0, graine, (64,), version == "adapte",
                                                    None, chemin_ckpt)
                    ligne = {"uid": obj["uid"], "graine": graine, "version": version,
                             "description": obj["texte"],
                             "chamfer": evaluation.distance_chamfer(reference, xyz)}
                    if clip is not None:
                        ligne["clip_cosinus"] = clip(obj["texte"], xyz, rgb)
                    lignes.append(ligne)

        sortie = Path(o["sortie"])
        sortie.mkdir(parents=True, exist_ok=True)
        champs = ["uid", "graine", "version", "description", "chamfer", "clip_cosinus"]
        with open(sortie / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=champs, extrasaction="ignore")
            w.writeheader()
            w.writerows(lignes)

        self.stdout.write("\nRésumé (plus petit = mieux pour Chamfer, plus grand = mieux pour CLIP) :")
        for version, mesures in evaluation.resume_par_version(lignes).items():
            for nom, v in mesures.items():
                self.stdout.write(f"  {version:8s} {nom:13s} moyenne {v['moyenne']:.5f}  "
                                  f"écart-type {v['ecart_type']:.5f}  n={v['n']}")
        gagne, total = evaluation.victoires_adapte(lignes)
        self.stdout.write(f"Chamfer : l'adapté fait mieux dans {gagne} cas sur {total} (appariés par objet et graine).")
        self.stdout.write(self.style.WARNING(
            "Résultats exploratoires : petit échantillon, et la validation a servi à choisir le checkpoint. "
            "Il faudrait un ensemble de test indépendant, et un jugement humain, avant de conclure."))
        self.stdout.write(self.style.SUCCESS(f"Détails : {sortie / 'benchmark.csv'}"))
