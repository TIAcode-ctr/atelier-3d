"""
Moteur Point-E : reprend les sections 4 et 8 du notebook de l'atelier.

  * modèle de base « base40M-textvec » (conditionné par le texte),
  * couche de sortie ajustée optionnelle (point_e_meilleur_ajustement.pt, module 5),
  * suréchantillonneur optionnel : 1 024 → 4 096 points,
  * modèle SDF + marching cubes pour obtenir une vraie surface.

Les modèles sont chargés une seule fois, au premier usage.
"""
import logging
import random
import threading

import numpy as np
from django.conf import settings

from . import checkpoint as ckpt

log = logging.getLogger("generateur")

NB_POINTS = 1024
NOM_MODELE = "base40M-textvec"

_verrou = threading.Lock()
_moteur = None


def obtenir_moteur():
    global _moteur
    with _verrou:
        if _moteur is None:
            _moteur = MoteurPointE()
    return _moteur


def _choisir_device(torch):
    voulu = settings.TEXTE3D["DEVICE"].lower()
    if voulu == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(voulu)


class MoteurPointE:
    def __init__(self):
        import torch
        from point_e.diffusion.configs import DIFFUSION_CONFIGS, diffusion_from_config

        self.torch = torch
        self.device = _choisir_device(torch)
        if self.device.type == "cpu":
            log.warning("Aucun GPU utilisé : la génération sera lente (plusieurs minutes).")
        log.info("Point-E : périphérique %s", self.device)

        self.diffusion = diffusion_from_config(DIFFUSION_CONFIGS[NOM_MODELE])
        self._modeles = {}
        self.infos_ajustement = {}   # époque, perte de validation… du checkpoint appliqué

    # --- Chargement des modèles --------------------------------------------
    def _charger(self, nom):
        from point_e.models.configs import MODEL_CONFIGS, model_from_config
        from point_e.models.download import load_checkpoint

        modele = model_from_config(MODEL_CONFIGS[nom], self.device)
        modele.eval()
        modele.load_state_dict(load_checkpoint(nom, self.device))
        return modele

    def base(self, ajuste=False, chemin=None):
        """Modèle d'origine, ou modèle d'origine + couche de sortie ajustée (module 5)."""
        chemin = chemin or settings.TEXTE3D["POIDS_AJUSTES"]
        cle = ("ajuste", str(chemin)) if ajuste else "base"
        if cle not in self._modeles:
            log.info("Chargement de Point-E (%s)…", "ajusté" if ajuste else "d'origine")
            modele = self._charger(NOM_MODELE)        # toujours repartir des poids officiels
            if ajuste:
                # Le checkpoint contient des états d'optimiseur : fichier de confiance (le vôtre).
                donnees = self.torch.load(chemin, map_location="cpu", weights_only=False)
                self.infos_ajustement = ckpt.verifier(donnees, NOM_MODELE)
                ckpt.appliquer_projection(modele, donnees)
            modele.eval()
            self._modeles[cle] = modele
        return self._modeles[cle]

    def surechantillonneur(self):
        from point_e.diffusion.configs import DIFFUSION_CONFIGS, diffusion_from_config

        if "upsample" not in self._modeles:
            log.info("Chargement du suréchantillonneur…")
            self._modeles["upsample"] = self._charger("upsample")
            self._modeles["upsample_diffusion"] = diffusion_from_config(DIFFUSION_CONFIGS["upsample"])
        return self._modeles["upsample"], self._modeles["upsample_diffusion"]

    def sdf(self):
        if "sdf" not in self._modeles:
            log.info("Chargement du modèle de surface (SDF)…")
            self._modeles["sdf"] = self._charger("sdf")
        return self._modeles["sdf"]

    # --- Génération du nuage de points ---------------------------------------
    def _sampler(self, modele, guidance, pas):
        from point_e.diffusion.sampler import PointCloudSampler

        if len(pas) > 1:
            m_sur, d_sur = self.surechantillonneur()
            sampler = PointCloudSampler(
                device=self.device,
                models=[modele, m_sur],
                diffusions=[self.diffusion, d_sur],
                num_points=[NB_POINTS, 4096 - NB_POINTS],
                aux_channels=["R", "G", "B"],
                guidance_scale=[guidance, 0.0],
                model_kwargs_key_filter=("texts", ""),  # le suréchantillonneur n'utilise pas le texte
                karras_steps=tuple(pas),
            )
            return sampler, sum(pas)
        sampler = PointCloudSampler(
            device=self.device,
            models=[modele],
            diffusions=[self.diffusion],
            num_points=[NB_POINTS],
            aux_channels=["R", "G", "B"],
            guidance_scale=[guidance],
            use_karras=(True,),
            karras_steps=(pas[0],),
            sigma_min=(1e-3,),
            sigma_max=(120,),
            s_churn=(3,),
            model_kwargs_key_filter=("texts",),
        )
        return sampler, pas[0]

    def generer_nuage(self, prompt, guidance, graine, pas, ajuste, rappel=None, chemin_ajuste=None):
        """Retourne (xyz, rgb) : tableaux (N, 3), couleurs entre 0 et 1."""
        torch = self.torch
        modele = self.base(ajuste, chemin_ajuste)
        modele.eval()
        # Reproductibilité : toutes les sources d'aléa (comme dans le notebook).
        random.seed(graine)
        np.random.seed(graine % (2**32))
        torch.manual_seed(graine)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(graine)
        sampler, total = self._sampler(modele, guidance, pas)

        derniers = None
        fp16 = settings.TEXTE3D["FP16"] and self.device.type == "cuda"
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=fp16):
            for i, x in enumerate(
                sampler.sample_batch_progressive(batch_size=1, model_kwargs=dict(texts=[prompt])), 1
            ):
                derniers = x
                if rappel:
                    rappel(min(i / total, 1.0))
        nuage = sampler.output_to_point_clouds(derniers)[0]

        xyz = np.asarray(nuage.coords, dtype=np.float32)
        rgb = np.stack([nuage.channels[c] for c in "RGB"], axis=1).astype(np.float32)
        if not (np.isfinite(xyz).all() and np.isfinite(rgb).all()):
            raise RuntimeError("Le modèle a produit des valeurs invalides. Essayez une autre graine.")
        return xyz, np.clip(rgb, 0.0, 1.0)

    # --- Surface ---------------------------------------------------------------
    def generer_surface(self, xyz, rgb, grille):
        """Marching cubes sur le champ de distance signée prédit. Retourne (verts, faces, rgb)."""
        from point_e.util.pc_to_mesh import marching_cubes_mesh
        from point_e.util.point_cloud import PointCloud

        nuage = PointCloud(coords=xyz, channels={c: rgb[:, i] for i, c in enumerate("RGB")})
        lot = 16384 if self.device.type == "cuda" else 4096  # gros lots : bien moins d'allers-retours
        maillage = marching_cubes_mesh(
            pc=nuage, model=self.sdf(), batch_size=lot, grid_size=grille, progress=False
        )
        couleurs = np.stack([maillage.vertex_channels[c] for c in "RGB"], axis=1)
        return maillage.verts, maillage.faces, np.clip(couleurs, 0, 1)

    def liberer_cache(self):
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()
