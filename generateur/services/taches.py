"""
Exécution des générations en arrière-plan.

Un seul thread de travail : un seul calcul à la fois sur le GPU, les autres
demandes attendent leur tour. Aucun Celery ni Redis à installer.

Les étapes affichées à l'écran sont les étapes réellement exécutées, avec leur durée :
on n'invente aucun pourcentage « temporel ». Une étape qui échoue est marquée comme
telle, et un résultat partiel (nuage sans surface) n'est jamais présenté comme réussi.

Remarque : lancez le serveur de développement avec --noreload
(python manage.py runserver --noreload) afin de ne charger les modèles
qu'une seule fois.
"""
import logging
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from django import db
from django.conf import settings
from django.utils import timezone

from ..models import Generation

log = logging.getLogger("generateur")

_executeur = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gen3d")
_verrou = threading.Lock()
_actifs = set()

ETAPES = [
    ("lecture", "Lecture de la description"),
    ("modele", "Préparation du modèle"),
    ("nuage", "Sculpture de l'objet"),
    ("surface", "Construction de la surface"),
    ("fermeture", "Fermeture des trous"),
    ("couleurs", "Mise en couleur"),
    ("controle", "Contrôle et mise à l'échelle"),
    ("export", "Export des fichiers"),
]
# Progression (%) au début de chaque étape.
DEBUT = {"lecture": 1, "modele": 6, "nuage": 14, "surface": 70, "fermeture": 80, "couleurs": 86, "controle": 90, "export": 95}
LIBELLE_COULEUR = {"auto": "couleurs avivées", "brut": "couleurs du modèle", "texte": "couleur du texte",
                   "perso": "couleur choisie"}
LIBELLE_METHODE = {"sdf": "surface Point-E", "poisson": "surface rapide (Poisson)"}


def lancer(pk):
    with _verrou:
        _actifs.add(str(pk))
    _executeur.submit(_executer, pk)


def est_actif(pk):
    with _verrou:
        return str(pk) in _actifs


def supprimer_fichiers(g):
    shutil.rmtree(g.dossier, ignore_errors=True)


def _maj(pk, **champs):
    Generation.objects.filter(pk=pk).update(**champs)


class Suivi:
    """Étapes réelles d'une génération, avec leur statut et leur durée (enregistrés en base)."""

    def __init__(self, pk):
        self.pk = pk
        self.etapes = [{"cle": c, "nom": n, "statut": "attente", "duree": None, "detail": ""} for c, n in ETAPES]
        self._debut = {}
        self._pct = 0
        self._sauver(progression=1, etape="Démarrage")

    def _etape(self, cle):
        return next(e for e in self.etapes if e["cle"] == cle)

    def _sauver(self, **extra):
        _maj(self.pk, etapes=self.etapes, **extra)

    def commencer(self, cle, detail=""):
        e = self._etape(cle)
        e.update(statut="en_cours", detail=detail)
        self._debut[cle] = time.monotonic()
        self._pct = max(self._pct, DEBUT[cle])
        self._sauver(progression=self._pct, etape=e["nom"])

    def terminer(self, cle, detail=None, statut="fait"):
        e = self._etape(cle)
        e["statut"] = statut
        e["duree"] = round(time.monotonic() - self._debut.get(cle, time.monotonic()), 1)
        if detail is not None:
            e["detail"] = detail
        self._sauver()

    def echec(self, cle, message):
        self.terminer(cle, message[:160], "echec")

    def ignorer(self, cle, motif):
        e = self._etape(cle)
        e.update(statut="ignore", detail=motif)
        self._sauver()

    def avancer(self, pct):
        pct = int(pct)
        if pct > self._pct:
            self._pct = pct
            _maj(self.pk, progression=pct)

    def resume(self):
        return [{k: e[k] for k in ("nom", "statut", "duree", "detail")} for e in self.etapes]


def _executer(pk):
    debut = time.monotonic()
    try:
        g = Generation.objects.get(pk=pk)
        _maj(pk, statut=Generation.Statut.EN_COURS)
        suivi = Suivi(pk)
        if _choisir_moteur(g) == "catalogue":
            resultat = _generer_catalogue(g, suivi)
        else:
            resultat = _generer_pointe(g, suivi)
        _maj(
            pk,
            statut=Generation.Statut.TERMINE,
            progression=100,
            etape="Objet prêt",
            duree_secondes=time.monotonic() - debut,
            termine_le=timezone.now(),
            **resultat,
        )
        log.info("Étapes [%s] : %s | total %.1f s", g.qualite,
                 " | ".join(f"{e['nom']} {e['duree'] if e['duree'] is not None else '-'} s" for e in suivi.etapes),
                 time.monotonic() - debut)
    except Exception as exc:  # noqa: BLE001 — on rapporte toute erreur à l'interface
        log.exception("Échec de la génération %s", pk)
        _maj(pk, statut=Generation.Statut.ERREUR, erreur=_message_utilisateur(exc),
             duree_secondes=time.monotonic() - debut)
    finally:
        with _verrou:
            _actifs.discard(str(pk))
        db.close_old_connections()


def _message_utilisateur(exc):
    texte = str(exc)
    if isinstance(exc, ImportError):
        return ("Les dépendances d'IA ne sont pas installées (Point-E, torch, transformers). "
                "Consultez le README, ou lancez le mode démonstration (TEXTE3D_MODE=demo).")
    if "out of memory" in texte.lower():
        return "Mémoire GPU insuffisante. Choisissez la finesse Rapide ou libérez le GPU."
    return texte[:300] or "Une erreur inattendue est survenue."


def _message_surface(exc):
    if isinstance(exc, ImportError):
        return "Open3D n'est pas installé"
    return str(exc)[:120] or exc.__class__.__name__


def _mettre_en_couleur(g, suivi, xyz, rgb, mesh_natif, axe, reparer, exact=False):
    """
    Étape « Mise en couleur » : enregistre les données sources (pour recolorer plus tard)
    puis applique le mode choisi. Un échec ici n'arrête pas la génération.
    Retourne (rgb_nuage, mesh, mode_effectif, note).
    """
    from . import maillage

    suivi.commencer("couleurs", LIBELLE_COULEUR.get(g.couleur_mode, g.couleur_mode))
    try:
        maillage.sauver_source(g.dossier, xyz, rgb, mesh_natif, axe, reparer, exact)
        rgb2, mesh2, mode_eff, note = maillage.colorer(g.couleur_mode, g.couleur_hex, g.texte, xyz, rgb, mesh_natif,
                                                        exact=exact)
        suivi.terminer("couleurs", LIBELLE_COULEUR.get(mode_eff, mode_eff))
        return rgb2, (mesh2 if mesh2 is not None else mesh_natif), mode_eff, note
    except Exception as exc:  # noqa: BLE001
        log.exception("Mise en couleur impossible pour %s", g.pk)
        suivi.echec("couleurs", str(exc))
        return rgb, mesh_natif, "brut", "Les couleurs n'ont pas pu être retouchées : couleurs du modèle conservées."


def _rapport(g, suivi, **extra):
    """Rapport JSON : paramètres, contrôles. Contient la description saisie, jamais sa traduction."""
    base = {
        "description": g.texte,
        "graine": int(g.graine),
        "taille_mm": g.taille_mm,
        "finesse": g.qualite,
        "forme_demandee": g.rendu,
        "fidelite_au_texte": g.fidelite,
        "modele": settings.TEXTE3D["MODE"],
        "etapes": suivi.resume(),
        "limite": ("Reconstruction géométrique pédagogique : aucune certification mécanique. "
                   "Un volume fermé ne garantit ni résistance, ni tolérances, ni imprimabilité."),
        "date": timezone.now().isoformat(timespec="seconds"),
    }
    base.update(extra)
    return base


# --- Choix du moteur ---------------------------------------------------------------
def _choisir_moteur(g):
    """catalogue : formes paramétriques parfaites ; ia : Point-E. En démonstration, toujours le catalogue."""
    from . import catalogue

    if settings.TEXTE3D["MODE"] == "demo":
        return "catalogue"
    reconnu = catalogue.reconnaitre(g.texte) is not None
    if g.moteur == "catalogue":
        if not reconnu:
            raise ValueError("Cet objet n'est pas dans le catalogue.")
        return "catalogue"
    return "catalogue" if (g.moteur == "auto" and reconnu) else "ia"


# --- Catalogue paramétrique ------------------------------------------------------------
def _generer_catalogue(g, suivi):
    import numpy as np
    import trimesh

    from . import catalogue, maillage

    cfg = settings.TEXTE3D["QUALITES"][g.qualite]
    avertissements = []
    suivi.commencer("lecture")
    trouve = catalogue.reconnaitre(g.texte)
    suivi.terminer("lecture", catalogue.libelle(trouve[0]) if trouve else "objet hors catalogue")
    suivi.commencer("modele")
    suivi.terminer("modele", "catalogue paramétrique" + (" (démo)" if settings.TEXTE3D["MODE"] == "demo" else ""))

    suivi.commencer("nuage", "construction de la forme")
    if trouve:
        cle, params = trouve
        mesh = catalogue.construire(cle, params, cfg["catalogue"])
    else:
        cle, params = "generique", {}
        mesh = catalogue.generique(cfg["catalogue"])
        avertissements.append("Objet hors catalogue : forme générique affichée (mode démonstration).")
    points, idx = trimesh.sample.sample_surface(mesh, 2048)
    couleurs_pts = np.asarray(mesh.visual.vertex_colors)[np.asarray(mesh.faces)[idx, 0]][:, :3] / 255.0
    suivi.terminer("nuage", f"{len(mesh.faces):,} faces".replace(",", " "))

    mesh_brut = None
    if g.rendu == Generation.Rendu.POINTS:
        suivi.ignorer("surface", "non demandée")
        suivi.ignorer("fermeture", "pas de surface")
    else:
        suivi.commencer("surface", "surface paramétrique")
        suivi.terminer("surface")
        suivi.ignorer("fermeture", "inutile : déjà fermée")
        mesh_brut = mesh

    nuage_rgb, mesh_final, mode_eff, note = _mettre_en_couleur(g, suivi, points, couleurs_pts, mesh_brut, "z", True, exact=True)

    mesh_mm, diag = None, {}
    if mesh_final is None:
        suivi.ignorer("controle", "non demandé")
    else:
        suivi.commencer("controle")
        mesh_mm = maillage.canoniser_mm(mesh_final, g.taille_mm, axe="z", reparer=True)
        diag = maillage.diagnostic(mesh_mm)
        suivi.terminer("controle", "fermée" if diag["ferme"] else "non fermée")

    suivi.commencer("export")
    avert = " ".join(avertissements)[:300]
    rapport = _rapport(g, suivi, statut="maillage_genere" if mesh_mm is not None else "nuage_seul",
                       forme_obtenue="surface" if mesh_mm is not None else "points",
                       moteur={"utilise": "catalogue", "objet": catalogue.libelle(cle) if trouve else "générique",
                               "parametres": params},
                       diagnostic=diag, avertissement=avert,
                       couleur={"mode_demande": g.couleur_mode, "mode_applique": mode_eff,
                                "teinte": g.couleur_hex or None, "note": note})
    nb_points, nb_faces = maillage.exporter_tout(g.dossier, points, nuage_rgb, mesh_mm, rapport, axe="z")
    suivi.terminer("export")
    return dict(a_maillage=mesh_mm is not None, nb_points=nb_points, nb_faces=nb_faces, diagnostic=diag,
                avertissement=avert, etapes=suivi.etapes, couleur_mode=mode_eff, note_couleur=note,
                moteur_utilise="catalogue")


def _fermer(g, suivi, mesh_natif, xyz, rgb):
    """Étape « Fermeture des trous » (Point-E). Retourne (maillage, avertissements)."""
    from . import fermeture

    if mesh_natif is None:
        suivi.ignorer("fermeture", "pas de surface")
        return mesh_natif, []
    if g.fermeture == "aucune":
        suivi.ignorer("fermeture", "désactivée")
        return mesh_natif, []
    cfg = settings.TEXTE3D["QUALITES"][g.qualite]["fermeture"]
    resolution = cfg["resolution"]
    rayon = max(1, round(settings.TEXTE3D["FERMETURE_RAYONS"][g.fermeture] * resolution / 96))
    suivi.commencer("fermeture", f"niveau {g.fermeture}")
    try:
        ferme = fermeture.fermer_surface(mesh_natif, xyz, rgb, resolution=resolution, rayon=rayon)
        suivi.terminer("fermeture", "solide fermé" if ferme.is_watertight else "partiellement fermé")
        return ferme, []
    except Exception as exc:  # noqa: BLE001
        log.exception("Fermeture impossible pour %s", g.pk)
        suivi.echec("fermeture", str(exc))
        return mesh_natif, ["La fermeture des trous a échoué : surface d'origine conservée."]


# --- Point-E ----------------------------------------------------------------------------
def _generer_pointe(g, suivi):
    from . import controles, maillage, pointe, traduction

    cfg = settings.TEXTE3D["QUALITES"][g.qualite]
    avertissements = []

    # 1. Lecture : la traduction reste interne, jamais affichée.
    suivi.commencer("lecture")
    prompt = traduction.fr_vers_en(g.texte)
    _maj(g.pk, prompt_interne=prompt)
    suivi.terminer("lecture")

    # 2. Modèle (chargé une seule fois ; préchargé au démarrage du serveur).
    suivi.commencer("modele")
    moteur = pointe.obtenir_moteur()
    moteur.base(g.modele_ajuste)
    suivi.terminer("modele", "GPU" if moteur.device.type == "cuda" else "processeur (lent)")
    if g.modele_ajuste and controles.hors_domaine(g.texte, settings.TEXTE3D["DOMAINE_AJUSTE"]):
        avertissements.append("Le modèle ajusté a appris sur des chaises : le résultat n'est pas garanti pour cet objet.")

    # 3. Nuage de points.
    pas = sum(cfg["pas"])
    suivi.commencer("nuage", f"{pas} pas de calcul")
    zone = DEBUT["surface"] - DEBUT["nuage"] - 1

    def progression(fraction):
        suivi.avancer(DEBUT["nuage"] + zone * fraction)

    xyz, rgb = moteur.generer_nuage(prompt, g.fidelite, g.graine, cfg["pas"], g.modele_ajuste, progression)
    suivi.terminer("nuage", f"{len(xyz)} points")

    # 4. Surface : méthode choisie, puis l'autre en repli, puis nuage de points.
    mesh_natif, methode = None, None
    if g.rendu == Generation.Rendu.POINTS:
        suivi.ignorer("surface", "non demandée")
    else:
        ordre = ["poisson", "sdf"] if g.rendu == Generation.Rendu.POISSON else ["sdf", "poisson"]
        suivi.commencer("surface", LIBELLE_METHODE[ordre[0]])
        echecs = []
        for essai in ordre:
            try:
                if essai == "sdf":
                    verts, faces, couleurs = moteur.generer_surface(xyz, rgb, cfg["grille"])
                    mesh_natif = maillage.surface_depuis_sdf(verts, faces, couleurs)
                else:
                    mesh_natif = maillage.surface_poisson(xyz, rgb, cfg["profondeur"])
                methode = essai
                break
            except Exception as exc:  # noqa: BLE001
                log.exception("Surface %s impossible pour %s", essai, g.pk)
                echecs.append(f"{LIBELLE_METHODE[essai]} : {_message_surface(exc)}")
        if mesh_natif is None:
            suivi.echec("surface", " ; ".join(echecs))
            avertissements.append("La surface n'a pas pu être reconstruite : l'objet est affiché en nuage de points.")
        else:
            suivi.terminer("surface", LIBELLE_METHODE[methode])
            if methode != ordre[0]:
                avertissements.append(f"{echecs[0]} : {LIBELLE_METHODE[methode]} utilisée à la place.")

    # 4b. Fermeture des trous : solide continu, sans fentes ni parties manquantes étroites.
    if g.rendu == Generation.Rendu.POINTS:
        suivi.ignorer("fermeture", "pas de surface")
    else:
        mesh_natif, avert_fermeture = _fermer(g, suivi, mesh_natif, xyz, rgb)
        avertissements += avert_fermeture

    # 5. Couleurs : nettoyage, éclat ou teinte choisie (sources conservées pour recolorer ensuite).
    rgb, mesh_natif, mode_eff, note = _mettre_en_couleur(g, suivi, xyz, rgb, mesh_natif, None, True)

    # 6. Contrôle : mise à l'échelle en mm et diagnostic.
    mesh_mm, diag = None, {}
    if mesh_natif is None:
        suivi.ignorer("controle", "pas de surface")
    else:
        suivi.commencer("controle")
        try:
            mesh_mm = maillage.canoniser_mm(mesh_natif, g.taille_mm)
            diag = maillage.diagnostic(mesh_mm)
            suivi.terminer("controle", "fermée" if diag["ferme"] else "non fermée")
        except Exception as exc:  # noqa: BLE001
            log.exception("Mise à l'échelle impossible pour %s", g.pk)
            suivi.echec("controle", _message_surface(exc))
            avertissements.append("L'objet n'a pas pu être mis à l'échelle : affichage en nuage de points.")

    # 7. Export.
    suivi.commencer("export")
    avert = " ".join(avertissements)[:300]
    info_ajuste = moteur.infos_ajustement if g.modele_ajuste else None
    rapport = _rapport(
        g, suivi,
        statut="maillage_genere" if mesh_mm is not None else "reconstruction_echouee" if g.rendu != "points" else "nuage_seul",
        forme_obtenue=(methode if mesh_mm is not None else "points"),
        diagnostic=diag, avertissement=avert,
        modele_ajuste=info_ajuste or False,
        moteur={"utilise": "ia", "fermeture": g.fermeture},
        device=str(moteur.device),
        couleur={"mode_demande": g.couleur_mode, "mode_applique": mode_eff,
                 "teinte": g.couleur_hex or None, "note": note},
    )
    nb_points, nb_faces = maillage.exporter_tout(g.dossier, xyz, rgb, mesh_mm, rapport)
    suivi.terminer("export")
    moteur.liberer_cache()
    return dict(a_maillage=mesh_mm is not None, nb_points=nb_points, nb_faces=nb_faces,
                diagnostic=diag, avertissement=avert, etapes=suivi.etapes,
                couleur_mode=mode_eff, note_couleur=note, moteur_utilise="ia")


# --- Préchauffage -----------------------------------------------------------------------
def prechauffer():
    """Charge traduction + Point-E + modèle de surface en arrière-plan au démarrage."""
    def _travail():
        try:
            from . import pointe, traduction

            t0 = time.monotonic()
            traduction.fr_vers_en("une table")
            moteur = pointe.obtenir_moteur()
            moteur.base(False)
            moteur.sdf()
            log.info("Modèles prêts sur %s en %.0f s : les générations seront rapides.",
                     moteur.device, time.monotonic() - t0)
        except Exception:  # noqa: BLE001
            log.exception("Préchargement impossible (les modèles se chargeront à la première demande).")

    _executeur.submit(_travail)
