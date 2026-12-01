import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from .models import Generation
from .services import (catalogue, checkpoint, controles, couleurs, evaluation, fermeture, maillage, recoloration,
                       taches)

REP_MEDIA = tempfile.mkdtemp()
REGLAGES = {
    "MODE": "demo", "DEVICE": "cpu", "POIDS_AJUSTES": Path("/inexistant.pt"),
    "AXE_HAUT": "z", "TRADUCTEUR": "", "MAX_CARACTERES": 200,
    "DOMAINE_AJUSTE": ["chaise", "fauteuil"], "ATELIER_DIR": Path("/inexistant"),
    "TAILLE_MM_DEFAUT": 50, "GRAINE_MAX": 2**32 - 1, "COULEURS_MELANGE": 0.5,
    "QUALITES": {"rapide": {"pas": (32,), "grille": 48, "profondeur": 6, "catalogue": 64,
                            "fermeture": {"resolution": 64}},
                 "standard": {"pas": (64,), "grille": 64, "profondeur": 7, "catalogue": 96,
                              "fermeture": {"resolution": 96}},
                 "haute": {"pas": (64, 64), "grille": 112, "profondeur": 8, "catalogue": 128,
                           "fermeture": {"resolution": 128}}},
    "FERMETURE_RAYONS": {"aucune": 0, "normale": 2, "forte": 5, "maximale": 9},
}


def nuage_sphere(n=1024, rayon=0.5, bruit=0.004, graine=1):
    rng = np.random.default_rng(graine)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    return v * rayon + rng.normal(0, bruit, (n, 3))


def peut_importer(nom):
    try:
        __import__(nom)
        return True
    except Exception:  # noqa: BLE001
        return False


# --- Parcours complet (mode démonstration) ----------------------------------------------
@override_settings(TEXTE3D=REGLAGES, MEDIA_ROOT=Path(REP_MEDIA))
class ParcoursTest(TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(REP_MEDIA, ignore_errors=True)
        super().tearDownClass()

    def poster(self, **donnees):
        return self.client.post(reverse("generateur:generations"), json.dumps(donnees),
                                content_type="application/json")

    def lancer(self, texte="Une table en bois", **champs):
        g = Generation.objects.create(session_key="s", texte=texte, **champs)
        taches._executer(g.pk)   # exécution directe, sans thread : test déterministe
        g.refresh_from_db()
        return g

    def test_page_accueil(self):
        rep = self.client.get(reverse("generateur:index"))
        self.assertContains(rep, "Atelier 3D")
        self.assertContains(rep, "Mode démonstration")
        self.assertContains(rep, 'id="taille"')

    def test_validation_des_parametres(self):
        self.assertEqual(self.poster(texte="ab").status_code, 400)
        self.assertEqual(self.poster(texte="12345").status_code, 400)
        self.assertEqual(self.poster(texte="a" * 201).status_code, 400)
        self.assertEqual(self.poster(texte="une table", taille_mm=0).status_code, 400)
        self.assertEqual(self.poster(texte="une table", taille_mm=501).status_code, 400)
        self.assertEqual(self.poster(texte="une table", graine=2**32).status_code, 400)

    @mock.patch("generateur.views.taches.lancer")     # pas de thread pendant le test
    def test_parametres_limites_acceptes(self, _lancer):
        rep = self.poster(texte="une table", taille_mm=500, graine=2**32 - 1)
        self.assertEqual(rep.status_code, 202)

    def test_generation_complete_ecrit_tous_les_fichiers(self):
        g = self.lancer("Une table en bois", taille_mm=80)
        self.assertEqual(g.statut, Generation.Statut.TERMINE)
        self.assertTrue(g.a_maillage)
        for nom in ("objet.ply", "objet.glb", "objet_mm.stl", "objet_m.stl", "objet.urdf",
                    "nuage.ply", "nuage.npz", "rapport.json", "export.zip"):
            self.assertTrue((g.dossier / nom).exists(), nom)
        self.assertAlmostEqual(max(g.diagnostic["dimensions_mm"]), 80, places=1)
        self.assertIn("ferme", g.diagnostic)

    def test_etapes_reelles_avec_durees(self):
        g = self.lancer()
        statuts = {e["cle"]: e["statut"] for e in g.etapes}
        self.assertTrue(set(statuts.values()) <= {"fait", "ignore"}, statuts)
        self.assertEqual(statuts["fermeture"], "ignore")            # le catalogue est déjà fermé
        self.assertTrue(all(e["duree"] is not None for e in g.etapes if e["statut"] == "fait"))
        self.assertEqual(g.progression, 100)

    def test_nuage_de_points_saute_la_surface(self):
        g = self.lancer(rendu=Generation.Rendu.POINTS)
        statuts = {e["cle"]: e["statut"] for e in g.etapes}
        self.assertEqual(statuts["surface"], "ignore")
        self.assertEqual(statuts["controle"], "ignore")
        self.assertFalse(g.a_maillage)
        self.assertFalse((g.dossier / "objet_mm.stl").exists())
        self.assertTrue((g.dossier / "objet.ply").exists())
        rapport = json.loads((g.dossier / "rapport.json").read_text(encoding="utf-8"))
        self.assertEqual(rapport["statut"], "nuage_seul")

    def test_rapport_et_api_sans_traduction(self):
        g = Generation.objects.create(session_key="s", texte="Une chaise", prompt_interne="a secret english chair")
        taches._executer(g.pk)
        g.refresh_from_db()
        from .views import serialiser
        rapport = (g.dossier / "rapport.json").read_text(encoding="utf-8")
        for contenu in (rapport, json.dumps(serialiser(g))):
            self.assertNotIn("secret english", contenu)
            self.assertNotIn("prompt_interne", contenu)
        self.assertIn("Une chaise", rapport)

    def test_archive_zip_contient_les_fichiers(self):
        g = self.lancer()
        with zipfile.ZipFile(g.dossier / "export.zip") as z:
            noms = set(z.namelist())
        self.assertTrue({"objet_mm.stl", "objet_m.stl", "objet.urdf", "objet.glb", "rapport.json"} <= noms)
        self.assertNotIn("export.zip", noms)

    def test_fichiers_proposes(self):
        g = self.lancer()
        noms = [f["nom"] for f in g.fichiers]
        self.assertIn("STL en millimètres", noms)
        g2 = self.lancer(rendu=Generation.Rendu.POINTS)
        self.assertNotIn("STL en millimètres", [f["nom"] for f in g2.fichiers])

    def test_suppression_reservee_au_proprietaire(self):
        self.client.session.save()
        g = Generation.objects.create(session_key="autre", texte="Une lampe")
        self.assertEqual(self.client.delete(reverse("generateur:detail", args=[g.pk])).status_code, 403)


# --- Maillage, repères, exports -----------------------------------------------------------
@override_settings(TEXTE3D=REGLAGES)
class MaillageTest(SimpleTestCase):
    def test_nettoyage_sdf_supprime_les_ilots_et_garde_les_couleurs(self):
        rng = np.random.default_rng(0)
        grosse = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        grosse.vertices += rng.normal(0, 0.004, grosse.vertices.shape)
        ilot = trimesh.creation.icosphere(subdivisions=0, radius=0.03)   # 20 faces ≈ 1,6 %
        ilot.apply_translation((0.9, 0, 0))
        brut = trimesh.util.concatenate([grosse, ilot])
        propre = maillage.surface_depuis_sdf(brut.vertices, brut.faces, np.tile([0.8, 0.3, 0.1], (len(brut.vertices), 1)))
        self.assertEqual(len(propre.split(only_watertight=False)), 1)
        self.assertLess(propre.bounds[1][0], 0.6)
        self.assertEqual(propre.visual.vertex_colors.shape[0], len(propre.vertices))

    def test_orientations(self):
        np.testing.assert_allclose(maillage.vers_z_haut([[0, 0, 1]], "z"), [[0, 0, 1]])
        np.testing.assert_allclose(maillage.vers_z_haut([[0, 1, 0]], "y"), [[0, 0, 1]])
        np.testing.assert_allclose(maillage.z_vers_y([[0, 0, 1]]), [[0, 1, 0]])
        # y natif → z haut → y visualiseur : aller-retour identique.
        p = np.array([[0.3, 0.7, -0.2]])
        np.testing.assert_allclose(maillage.z_vers_y(maillage.vers_z_haut(p, "y")), p)

    def test_mise_a_l_echelle_pose_l_objet_sur_z0(self):
        boite = trimesh.creation.box(extents=(0.2, 0.8, 0.2))           # grand en y
        m = maillage.canoniser_mm(boite, 100, axe="y")                   # y natif → z haut
        self.assertAlmostEqual(float(m.extents[2]), 100, places=3)
        self.assertAlmostEqual(float(m.bounds[0, 2]), 0, places=6)
        self.assertAlmostEqual(float(m.centroid[0]), 0, places=6)

    def test_diagnostic_boite_fermee(self):
        m = maillage.canoniser_mm(trimesh.creation.box(extents=(1, 2, 3)), 60)
        d = maillage.diagnostic(m)
        self.assertTrue(d["ferme"] and d["volume_valide"])
        self.assertEqual(sorted(d["dimensions_mm"]), [20.0, 40.0, 60.0])
        self.assertAlmostEqual(d["volume_mm3"], 20 * 40 * 60, delta=1)

    def test_urdf_et_stl_unites(self):
        with tempfile.TemporaryDirectory() as t:
            m = maillage.canoniser_mm(trimesh.creation.box(extents=(1, 1, 1)), 50)
            maillage.exporter_tout(Path(t), nuage_sphere(64), np.ones((64, 3)), m, {"description": "x"})
            stl_mm = trimesh.load(Path(t) / "objet_mm.stl")
            stl_m = trimesh.load(Path(t) / "objet_m.stl")
            self.assertAlmostEqual(float(max(stl_mm.extents)), 50, places=2)
            self.assertAlmostEqual(float(max(stl_m.extents)), 0.05, places=5)
            urdf = (Path(t) / "objet.urdf").read_text(encoding="utf-8")
            self.assertIn("objet_m.stl", urdf)
            self.assertIn('size="0.050000 0.050000 0.050000"', urdf)
            glb = trimesh.load(Path(t) / "objet.glb")       # y haut, mètres, posé sur y = 0
            self.assertAlmostEqual(float(glb.bounds[0, 1]), 0, places=5)
            self.assertAlmostEqual(float(glb.bounds[1, 1]), 0.05, places=5)

    @unittest.skipUnless(peut_importer("open3d"), "Open3D n'est pas installé")
    def test_poisson_reconstruit_une_sphere_coloree(self):
        xyz = nuage_sphere()
        mesh = maillage.surface_poisson(xyz, np.tile([0.9, 0.4, 0.1], (len(xyz), 1)), profondeur=6)
        self.assertGreater(len(mesh.faces), 100)
        self.assertEqual(mesh.visual.kind, "vertex")
        # La surface reconstruite reste proche de la sphère d'origine.
        rayons = np.linalg.norm(mesh.vertices - mesh.vertices.mean(axis=0), axis=1)
        self.assertAlmostEqual(float(np.median(rayons)), 0.5, delta=0.08)

    @unittest.skipUnless(peut_importer("open3d"), "Open3D n'est pas installé")
    def test_poisson_refuse_un_nuage_insuffisant_ou_invalide(self):
        with self.assertRaises(ValueError):
            maillage.surface_poisson(nuage_sphere(10), np.ones((10, 3)))
        mauvais = nuage_sphere(64)
        mauvais[0, 0] = np.nan
        with self.assertRaises(ValueError):
            maillage.surface_poisson(mauvais, np.ones((64, 3)))



# --- Checkpoint du module 5 --------------------------------------------------------------------
class FauxCouche:
    def __init__(self):
        self.recu = None

    def load_state_dict(self, etat, strict=True):
        self.recu = (etat, strict)


class FauxModele:
    def __init__(self):
        self.couche = FauxCouche()

    def named_modules(self):
        return {"": self, "backbone.output_proj": self.couche}


class CheckpointTest(SimpleTestCase):
    VALIDE = {"modele": "base40M-textvec", "projection": "backbone.output_proj",
              "projection_state_dict": {"w": 1}, "epoque": 7, "meilleure_perte_val": 0.0123,
              "optimiseur_state_dict": {}}

    def test_verification_et_metadonnees(self):
        infos = checkpoint.verifier(self.VALIDE, "base40M-textvec")
        self.assertEqual(infos, {"epoque": 7, "perte_validation": 0.0123, "couche": "backbone.output_proj"})

    def test_rejette_un_ancien_format_ou_un_autre_modele(self):
        with self.assertRaisesRegex(RuntimeError, "clés absentes"):
            checkpoint.verifier({"w": 1}, "base40M-textvec")
        with self.assertRaisesRegex(RuntimeError, "pas pour"):
            checkpoint.verifier(self.VALIDE, "base300M")
        with self.assertRaises(RuntimeError):
            checkpoint.verifier([1, 2], "base40M-textvec")

    def test_applique_uniquement_la_couche_nommee_en_mode_strict(self):
        modele = FauxModele()
        checkpoint.appliquer_projection(modele, self.VALIDE)
        self.assertEqual(modele.couche.recu, ({"w": 1}, True))

    def test_couche_introuvable(self):
        with self.assertRaisesRegex(RuntimeError, "introuvable"):
            checkpoint.appliquer_projection(FauxModele(), {**self.VALIDE, "projection": "autre"})


# --- Évaluation (module 6) -------------------------------------------------------------------------
class EvaluationTest(SimpleTestCase):
    def test_chamfer_identique_nul(self):
        x = nuage_sphere(200)
        self.assertAlmostEqual(evaluation.distance_chamfer(x, x), 0.0, places=9)

    def test_chamfer_invariant_translation_et_echelle(self):
        x = nuage_sphere(200)
        self.assertAlmostEqual(evaluation.distance_chamfer(x, x * 7 + 3), 0.0, places=6)

    def test_chamfer_croit_avec_la_difference_de_forme(self):
        sphere = nuage_sphere(300)
        ellipse = sphere * np.array([1.0, 1.0, 0.3])
        plus_loin = sphere * np.array([1.0, 0.1, 0.1])
        self.assertLess(evaluation.distance_chamfer(sphere, ellipse), evaluation.distance_chamfer(sphere, plus_loin))

    def test_normalisation_erreurs(self):
        with self.assertRaises(ValueError):
            evaluation.normaliser_xyz(np.zeros((10, 2)))
        with self.assertRaises(ValueError):
            evaluation.normaliser_xyz(np.ones((10, 3)))          # aucune étendue
        n = evaluation.normaliser_xyz(nuage_sphere(100))
        self.assertAlmostEqual(float(np.ptp(n, axis=0).max()), 1.0, places=5)

    def test_resume_et_comparaison_appariee(self):
        lignes = []
        for uid, (i, a) in {"u1": (0.30, 0.20), "u2": (0.10, 0.15), "u3": (0.50, 0.40)}.items():
            lignes.append({"uid": uid, "graine": 11, "version": "initial", "chamfer": i})
            lignes.append({"uid": uid, "graine": 11, "version": "adapte", "chamfer": a})
        resume = evaluation.resume_par_version(lignes, mesures=("chamfer",))
        self.assertAlmostEqual(resume["initial"]["chamfer"]["moyenne"], 0.30)
        self.assertEqual(resume["adapte"]["chamfer"]["n"], 3)
        self.assertEqual(evaluation.victoires_adapte(lignes), (2, 3))

    def test_vues_pour_clip(self):
        images = evaluation.vues_xyz(nuage_sphere(100), np.full((100, 3), 0.5))
        self.assertEqual(len(images), 3)
        self.assertEqual(images[0].size, (300, 300))


class ControlesTest(SimpleTestCase):
    def test_domaine_du_modele_ajuste(self):
        domaine = ["chaise", "fauteuil", "siège"]
        self.assertFalse(controles.hors_domaine("Une chaise rouge", domaine))
        self.assertFalse(controles.hors_domaine("Deux CHAISES en bois", domaine))
        self.assertFalse(controles.hors_domaine("un siege moderne", domaine))
        self.assertTrue(controles.hors_domaine("Un support robotique à deux trous", domaine))


# --- Couleurs --------------------------------------------------------------------------------------
def sphere_coloree(bruit=0.18, graine=0):
    rng = np.random.default_rng(graine)
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    base = np.tile([0.55, 0.20, 0.18], (len(m.vertices), 1))
    return m, np.clip(base + rng.normal(0, bruit, base.shape), 0, 1)


def dispersion(c):
    return float(np.mean(np.std(c, axis=0)))


class CouleursTest(SimpleTestCase):
    def test_detection_du_mot_de_couleur(self):
        self.assertEqual(couleurs.couleur_du_texte("Une chaise rouge moderne")[0], "rouge")
        self.assertEqual(couleurs.couleur_du_texte("des chaises BLEUES")[0], "bleu")
        self.assertEqual(couleurs.couleur_du_texte("un vase bleu marine")[0], "bleu marine")
        self.assertEqual(couleurs.couleur_du_texte("une lampe dorée")[0], "dore")
        self.assertIsNone(couleurs.couleur_du_texte("un support robotique"))
        self.assertIsNone(couleurs.couleur_du_texte("la bordure ouvre"))   # pas de faux positif

    def test_hex(self):
        np.testing.assert_allclose(couleurs.hex_vers_rgb01("#ff0000"), [1, 0, 0])
        for mauvais in ("ff0000", "#ff00", "#gg0000", "", None):
            with self.assertRaises(ValueError):
                couleurs.hex_vers_rgb01(mauvais)

    def test_le_lissage_supprime_les_taches(self):
        m, bruit = sphere_coloree()
        lisse = couleurs.lisser_sur_maillage(bruit, m.faces)
        self.assertLess(dispersion(lisse), dispersion(bruit) / 3)

    def test_ameliorer_augmente_la_saturation_sans_sortir_de_0_1(self):
        terne = np.tile([0.50, 0.40, 0.38], (50, 1))
        vif = couleurs.ameliorer(terne)
        sat = lambda c: float(np.mean(c.max(axis=1) - c.min(axis=1)))
        self.assertGreater(sat(vif), sat(terne))
        self.assertTrue(vif.min() >= 0 and vif.max() <= 1)

    def test_recolorer_garde_le_relief_lumineux(self):
        gris = np.linspace(0.1, 0.9, 200)[:, None].repeat(3, axis=1)
        orange = couleurs.recolorer(gris, np.array([1.0, 0.48, 0.10]))
        lum = orange @ np.array([0.2126, 0.7152, 0.0722])
        self.assertTrue(np.all(np.diff(lum) >= -1e-9))             # même ordre sombre → clair
        self.assertGreater(orange[-1, 0], orange[-1, 2])           # dominante orange

    def test_transfert_depuis_le_nuage(self):
        xyz = np.array([[0.0, 0, 0], [1.0, 0, 0]])
        rgb = np.array([[1.0, 0, 0], [0, 0, 1.0]])
        sommets = np.array([[0.05, 0, 0], [0.95, 0, 0]])
        c = couleurs.transferer_depuis_nuage(sommets, xyz, rgb, k=2)
        self.assertGreater(c[0, 0], 0.8)
        self.assertGreater(c[1, 2], 0.8)

    def test_modes_via_appliquer(self):
        m, bruit = sphere_coloree()
        xyz = m.vertices[::4]
        nuage = np.tile([0.55, 0.2, 0.18], (len(xyz), 1))
        args = (xyz, nuage, m.vertices, m.faces, bruit)
        _, brut, mode, _ = couleurs.appliquer("brut", None, "x", *args)
        np.testing.assert_allclose(brut, bruit)
        self.assertEqual(mode, "brut")
        _, auto, mode, _ = couleurs.appliquer("auto", None, "x", *args)
        self.assertLess(dispersion(auto), dispersion(bruit))
        _, txt, mode, note = couleurs.appliquer("texte", None, "un vase bleu", *args)
        self.assertEqual(mode, "texte")
        self.assertIn("bleu", note)
        self.assertGreater(txt.mean(axis=0)[2], txt.mean(axis=0)[0])      # dominante bleue
        _, sans, mode, note = couleurs.appliquer("texte", None, "un support", *args)
        self.assertEqual(mode, "auto")                                     # repli, avec explication
        self.assertIn("Aucune couleur", note)
        _, perso, mode, _ = couleurs.appliquer("perso", "#ff7a1a", "x", *args)
        self.assertEqual(mode, "perso")
        with self.assertRaises(ValueError):
            couleurs.appliquer("perso", "orange", "x", *args)
        with self.assertRaises(ValueError):
            couleurs.appliquer("inconnu", None, "x", *args)

    def test_couleurs_exactes_du_catalogue_ne_sont_pas_floutees(self):
        m, _ = sphere_coloree()
        # Deux zones nettement colorées : un lissage les mélangerait, le mode exact non.
        rgb = np.where((m.vertices[:, 2] > 0)[:, None], [[0.9, 0.1, 0.1]], [[0.1, 0.1, 0.9]])
        xyz = m.vertices[::4]
        nuage = np.where((xyz[:, 2] > 0)[:, None], [[0.9, 0.1, 0.1]], [[0.1, 0.1, 0.9]])
        args = ("x" and None, "x", xyz, nuage, m.vertices, m.faces, rgb)
        _, exact, mode, _ = couleurs.appliquer("auto", *args[0:1], *args[1:], exact=True)
        np.testing.assert_allclose(exact, rgb)
        self.assertEqual(mode, "auto")
        _, lisse, _, _ = couleurs.appliquer("auto", None, "x", xyz, nuage, m.vertices, m.faces, rgb)
        self.assertFalse(np.allclose(lisse, rgb))                          # le lissage standard modifie
        _, rec, mode, _ = couleurs.appliquer("perso", "#ff7a1a", "x", xyz, nuage, m.vertices, m.faces, rgb, exact=True)
        self.assertEqual(mode, "perso")

    def test_nuage_seul(self):
        xyz = nuage_sphere(200)
        rgb = np.tile([0.5, 0.4, 0.4], (200, 1))
        n, s, mode, _ = couleurs.appliquer("perso", "#2f9e5b", "x", xyz, rgb)
        self.assertIsNone(s)
        self.assertGreater(n.mean(axis=0)[1], n.mean(axis=0)[0])           # dominante verte


@override_settings(TEXTE3D=REGLAGES, MEDIA_ROOT=Path(REP_MEDIA))
class RecolorationTest(TestCase):
    def creer(self, **champs):
        g = Generation.objects.create(session_key="s", texte="Une chaise rouge moderne", **champs)
        taches._executer(g.pk)
        g.refresh_from_db()
        return g

    def moyenne_ply(self, g):
        nuage = trimesh.load(g.dossier / "objet.ply")
        return np.asarray(nuage.visual.vertex_colors)[:, :3].astype(float).mean(axis=0)

    def poster(self, g, **donnees):
        return self.client.post(reverse("generateur:couleurs", args=[g.pk]), json.dumps(donnees),
                                content_type="application/json")

    def test_la_generation_garde_les_sources_hors_du_zip(self):
        g = self.creer()
        self.assertTrue((g.dossier / "source.npz").exists())
        self.assertTrue(bool(np.load(g.dossier / "source.npz")["exact"]))   # catalogue : couleurs exactes
        self.assertTrue(g.peut_recolorer)
        with zipfile.ZipFile(g.dossier / "export.zip") as z:
            self.assertNotIn("source.npz", z.namelist())
        self.assertIn("couleur", json.loads((g.dossier / "rapport.json").read_text(encoding="utf-8")))

    def test_recoloration_change_les_couleurs_et_invalide_le_cache(self):
        g = self.creer(couleur_mode="brut")
        avant = self.moyenne_ply(g)
        v0 = g.version_fichiers
        recoloration.recolorer_generation(g, "perso", "#2f9e5b")        # vert
        g.refresh_from_db()
        apres = self.moyenne_ply(g)
        self.assertGreater(apres[1], apres[0])                          # vert dominant
        self.assertFalse(np.allclose(avant, apres))
        self.assertEqual(g.couleur_mode, "perso")
        self.assertEqual(g.couleur_hex, "#2f9e5b")
        self.assertEqual(g.version_fichiers, v0 + 1)
        self.assertIn(f"?v={g.version_fichiers}", g.url_ply)
        rapport = json.loads((g.dossier / "rapport.json").read_text(encoding="utf-8"))
        self.assertEqual(rapport["couleur"]["mode_applique"], "perso")
        # La géométrie ne bouge pas : mêmes dimensions.
        self.assertAlmostEqual(max(g.diagnostic["dimensions_mm"]), g.taille_mm, places=1)

    def test_on_peut_revenir_aux_couleurs_d_origine(self):
        g = self.creer(couleur_mode="auto")
        origine = self.moyenne_ply(g)
        recoloration.recolorer_generation(g, "perso", "#0b2146")
        teinte = self.moyenne_ply(g)
        self.assertFalse(np.allclose(teinte, origine, atol=3))
        recoloration.recolorer_generation(g, "brut", "")
        g.refresh_from_db()
        self.assertEqual(g.couleur_mode, "brut")
        # Catalogue : les couleurs d'origine sont exactes, on les retrouve à l'identique.
        np.testing.assert_allclose(self.moyenne_ply(g), origine, atol=1.5)

    def test_texte_sans_couleur_se_replie_avec_note(self):
        g = Generation.objects.create(session_key="s", texte="Un support robotique", couleur_mode="texte")
        taches._executer(g.pk)
        g.refresh_from_db()
        self.assertEqual(g.couleur_mode, "auto")
        self.assertIn("Aucune couleur", g.note_couleur)

    def test_api_recolorer(self):
        self.client.get(reverse("generateur:index"))        # crée la session
        cle = self.client.session.session_key
        g = Generation.objects.create(session_key=cle, texte="Une chaise rouge")
        taches._executer(g.pk)
        rep = self.poster(g, couleur_mode="perso", couleur_hex="#ff7a1a")
        self.assertEqual(rep.status_code, 200)
        data = rep.json()
        self.assertEqual(data["couleur_mode"], "perso")
        self.assertEqual(data["couleur_hex"], "#ff7a1a")
        self.assertIn("?v=1", data["url_ply"])
        self.assertTrue(data["peut_recolorer"])

    def test_api_refus(self):
        self.client.get(reverse("generateur:index"))
        cle = self.client.session.session_key
        g = Generation.objects.create(session_key=cle, texte="Une chaise rouge")
        taches._executer(g.pk)
        self.assertEqual(self.poster(g, couleur_mode="perso", couleur_hex="orange").status_code, 400)
        self.assertEqual(self.poster(g, couleur_mode="perso").status_code, 400)
        self.assertEqual(self.poster(g, couleur_mode="zzz").status_code, 400)
        autre = Generation.objects.create(session_key="autre", texte="Une table")
        taches._executer(autre.pk)
        self.assertEqual(self.poster(autre, couleur_mode="auto").status_code, 403)
        attente = Generation.objects.create(session_key=cle, texte="Une lampe")
        self.assertEqual(self.poster(attente, couleur_mode="auto").status_code, 409)

    def test_creation_ancienne_sans_source(self):
        self.client.get(reverse("generateur:index"))
        cle = self.client.session.session_key
        g = Generation.objects.create(session_key=cle, texte="Une chaise rouge")
        taches._executer(g.pk)
        (g.dossier / "source.npz").unlink()
        rep = self.poster(g, couleur_mode="auto")
        self.assertEqual(rep.status_code, 409)
        self.assertIn("relancez", rep.json()["erreur"])

    @mock.patch("generateur.views.taches.lancer")
    def test_generation_avec_couleur_choisie_et_validation(self, _lancer):
        rep = self.client.post(reverse("generateur:generations"),
                               json.dumps({"texte": "une table", "couleur_mode": "perso", "couleur_hex": "#2f9e5b"}),
                               content_type="application/json")
        self.assertEqual(rep.status_code, 202)
        self.assertEqual(rep.json()["couleur_hex"], "#2f9e5b")
        mauvais = self.client.post(reverse("generateur:generations"),
                                   json.dumps({"texte": "une table", "couleur_mode": "perso", "couleur_hex": "vert"}),
                                   content_type="application/json")
        self.assertEqual(mauvais.status_code, 400)
        # Une teinte envoyée avec un autre mode est ignorée.
        ok = self.client.post(reverse("generateur:generations"),
                              json.dumps({"texte": "une lampe", "couleur_mode": "auto", "couleur_hex": "vert"}),
                              content_type="application/json")
        self.assertIn(ok.status_code, (202, 409))


# --- Catalogue paramétrique ----------------------------------------------------------------------------
class CatalogueTest(SimpleTestCase):
    def test_reconnaissance(self):
        r = catalogue.reconnaitre
        self.assertEqual(r("Une chaise rouge moderne")[0], "chaise")
        self.assertEqual(r("Un tabouret de bar noir"), ("tabouret", {"bar": True}))
        self.assertEqual(r("une table basse carrée")[0], "table_basse")
        self.assertEqual(r("une table ronde en bois"), ("table", {"rond": True}))
        self.assertEqual(r("une grande lampe sur pied")[0], "lampadaire")
        self.assertEqual(r("un bras robotique")[0], "bras_robot")
        self.assertEqual(r("un robot à roues")[0], "robot_roues")
        self.assertEqual(r("une chaise à trois pieds avec accoudoirs")[1], {"pieds": 3, "accoudoirs": True})
        self.assertEqual(r("un vase élancé")[1], {"elance": True})
        self.assertIsNone(r("un support de moteur à deux trous"))
        self.assertIsNone(r("la bordure ouvre"))

    def test_chaque_objet_est_un_solide_ferme_d_une_seule_piece(self):
        for cle in catalogue.OBJETS:
            m = catalogue.construire(cle, {}, 96)   # résolution minimale réellement utilisée (« rapide »)
            self.assertTrue(m.is_watertight, cle)
            self.assertTrue(m.is_volume, cle)
            self.assertEqual(len(m.split(only_watertight=False)), 1, f"{cle} : pièce flottante")
            self.assertAlmostEqual(float(m.bounds[0][2]), 0, delta=0.03, msg=f"{cle} doit poser sur z = 0")

    def test_variantes_restent_des_solides_d_une_seule_piece(self):
        variantes = [("table", {"rond": True}), ("table", {"carre": True}), ("table", {"pieds": 3}),
                     ("chaise", {"pieds": 3, "accoudoirs": True}), ("tabouret", {"bar": True}),
                     ("tabouret", {"pieds": 3, "bar": True}), ("vase", {"elance": True}),
                     ("canape", {"largeur": 1.25}), ("table_basse", {"rond": True})]
        for cle, params in variantes:
            m = catalogue.construire(cle, params, 96)
            self.assertTrue(m.is_volume, (cle, params))
            self.assertEqual(len(m.split(only_watertight=False)), 1, (cle, params))

    def test_les_adjectifs_changent_les_dimensions(self):
        ronde = catalogue.construire("table", {"rond": True}, 80).extents
        self.assertAlmostEqual(float(ronde[0]), float(ronde[1]), delta=0.03)
        haute = catalogue.construire("chaise", {"hauteur": 1.25}, 80).extents[2]
        normale = catalogue.construire("chaise", {}, 80).extents[2]
        self.assertGreater(haute, normale * 1.1)

    def test_couleurs_par_piece_et_determinisme(self):
        a = catalogue.construire("lampe", {}, 80)
        b = catalogue.construire("lampe", {}, 80)
        self.assertEqual(len(a.vertices), len(b.vertices))
        self.assertGreater(len({tuple(c) for c in np.asarray(a.visual.vertex_colors)[:, :3]}), 2)   # plusieurs pièces colorées

    @unittest.skipUnless(peut_importer("fast_simplification"), "fast-simplification n'est pas installé")
    def test_allegement_reduit_les_faces_sans_perdre_l_etancheite_ni_les_couleurs(self):
        leger = catalogue.construire("fauteuil", {}, 96)
        self.assertTrue(leger.is_watertight and leger.is_volume)
        self.assertEqual(len(leger.split(only_watertight=False)), 1)
        self.assertLess(len(leger.faces), 30_000)                  # contre ~78 000 sans allègement
        self.assertGreaterEqual(len(leger.faces), 12_000)           # jamais plus bas que le plancher
        self.assertGreater(len({tuple(c) for c in np.asarray(leger.visual.vertex_colors)[:, :3]}), 5)

    def test_allegement_ne_degrade_pas_un_maillage_deja_leger(self):
        petit = trimesh.creation.icosphere(subdivisions=2)
        petit.visual.vertex_colors = np.tile([10, 20, 30, 255], (len(petit.vertices), 1))
        self.assertEqual(len(catalogue.alleger(petit).faces), len(petit.faces))

    def test_forme_generique(self):
        m = catalogue.generique(64)
        self.assertTrue(m.is_volume)
        self.assertEqual(len(m.split(only_watertight=False)), 1)


# --- Fermeture des trous ----------------------------------------------------------------------------------
def sphere_avec_fente(largeur, sub=5):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=0.5)
    garde = ~(np.abs(m.triangles_center[:, 2]) < largeur / 2)
    return trimesh.Trimesh(m.vertices, m.faces[garde], process=False)


class FermetureTest(SimpleTestCase):
    VOLUME = 4 / 3 * np.pi * 0.5 ** 3

    def test_ferme_les_fentes_etroites_normale(self):
        m = sphere_avec_fente(0.03)                       # fente de 3 % du diamètre
        self.assertFalse(m.is_watertight)
        f = fermeture.fermer_surface(m, resolution=96, rayon=2)
        self.assertTrue(f.is_watertight and f.is_volume)
        self.assertGreater(abs(f.volume), 0.9 * self.VOLUME)             # intérieur comblé, pas une coque

    def test_forte_comble_plus_large_que_normale(self):
        m = sphere_avec_fente(0.07)                       # 7 % : hors de portée de « normale »
        normale = fermeture.fermer_surface(m, resolution=96, rayon=2)
        forte = fermeture.fermer_surface(m, resolution=96, rayon=5)
        self.assertLess(abs(normale.volume), 0.5 * self.VOLUME)          # fente toujours ouverte
        self.assertGreater(abs(forte.volume), 0.9 * self.VOLUME)

    def test_les_tres_grandes_ouvertures_restent_ouvertes(self):
        m = sphere_avec_fente(0.20)                       # 20 % : on n'invente pas la matière manquante
        f = fermeture.fermer_surface(m, resolution=96, rayon=5)
        self.assertLess(abs(f.volume), 0.5 * self.VOLUME)

    def test_plaque_fine_conservee_avec_ses_couleurs(self):
        plaque = trimesh.creation.box(extents=(0.6, 0.6, 0.02))
        plaque.visual.vertex_colors = np.tile([200, 40, 40, 255], (len(plaque.vertices), 1))
        f = fermeture.fermer_surface(plaque, resolution=96, rayon=2)
        self.assertTrue(f.is_watertight)
        self.assertGreater(f.volume, 0.5 * 0.6 * 0.6 * 0.02)
        np.testing.assert_allclose(np.asarray(f.visual.vertex_colors)[:, :3].mean(axis=0), [200, 40, 40], atol=2)

    def test_nuage_seul_donne_un_solide(self):
        xyz = nuage_sphere(1024)
        vide = trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int), process=False)
        f = fermeture.fermer_surface(vide, xyz=xyz, rgb=np.full((1024, 3), 0.5), resolution=96, rayon=3)
        self.assertTrue(f.is_volume)

    def test_refuse_sans_matiere(self):
        vide = trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int), process=False)
        with self.assertRaises(ValueError):
            fermeture.fermer_surface(vide)


class SuiviFactice:
    def __init__(self):
        self.appels = []

    def commencer(self, cle, detail=""):
        self.appels.append(("commencer", cle))

    def terminer(self, cle, detail=None, statut="fait"):
        self.appels.append(("terminer", cle, detail))

    def echec(self, cle, message):
        self.appels.append(("echec", cle))

    def ignorer(self, cle, motif):
        self.appels.append(("ignorer", cle, motif))


@override_settings(TEXTE3D=REGLAGES)
class EtapeFermetureTest(SimpleTestCase):
    def g(self, niveau):
        from types import SimpleNamespace
        return SimpleNamespace(pk="x", fermeture=niveau, qualite="rapide")

    def test_aucune_ne_change_rien(self):
        m = sphere_avec_fente(0.03)
        s = SuiviFactice()
        sortie, avert = taches._fermer(self.g("aucune"), s, m, None, None)
        self.assertIs(sortie, m)
        self.assertEqual(avert, [])
        self.assertIn(("ignorer", "fermeture", "désactivée"), s.appels)

    def test_normale_ferme(self):
        m = sphere_avec_fente(0.03, sub=4)
        sortie, avert = taches._fermer(self.g("normale"), SuiviFactice(), m, None, None)
        self.assertTrue(sortie.is_watertight)
        self.assertEqual(avert, [])

    def test_echec_conserve_la_surface_et_avertit(self):
        vide = trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int), process=False)
        s = SuiviFactice()
        sortie, avert = taches._fermer(self.g("normale"), s, vide, None, None)
        self.assertIs(sortie, vide)
        self.assertEqual(len(avert), 1)
        self.assertIn(("echec", "fermeture"), s.appels)

    def test_pas_de_surface(self):
        s = SuiviFactice()
        sortie, avert = taches._fermer(self.g("normale"), s, None, None, None)
        self.assertIsNone(sortie)
        self.assertEqual(avert, [])


# --- Choix du moteur --------------------------------------------------------------------------------------
class ChoixMoteurTest(SimpleTestCase):
    def g(self, texte, moteur):
        from types import SimpleNamespace
        return SimpleNamespace(texte=texte, moteur=moteur)

    @override_settings(TEXTE3D={**REGLAGES, "MODE": "pointe"})
    def test_selection(self):
        c = taches._choisir_moteur
        self.assertEqual(c(self.g("Une chaise rouge", "auto")), "catalogue")
        self.assertEqual(c(self.g("Un support de moteur", "auto")), "ia")
        self.assertEqual(c(self.g("Une chaise rouge", "ia")), "ia")
        self.assertEqual(c(self.g("Une chaise rouge", "catalogue")), "catalogue")
        with self.assertRaises(ValueError):
            c(self.g("Un support de moteur", "catalogue"))

    @override_settings(TEXTE3D={**REGLAGES, "MODE": "demo"})
    def test_la_demonstration_n_utilise_que_le_catalogue(self):
        self.assertEqual(taches._choisir_moteur(self.g("Un support de moteur", "ia")), "catalogue")


@override_settings(TEXTE3D=REGLAGES, MEDIA_ROOT=Path(REP_MEDIA))
class MoteurDeBoutEnBoutTest(TestCase):
    def test_un_tabouret_de_bar_est_un_solide_parfait(self):
        g = Generation.objects.create(session_key="s", texte="Un tabouret de bar noir", taille_mm=100)
        taches._executer(g.pk)
        g.refresh_from_db()
        self.assertEqual(g.statut, Generation.Statut.TERMINE)
        self.assertEqual(g.moteur_utilise, "catalogue")
        self.assertTrue(g.diagnostic["ferme"] and g.diagnostic["volume_valide"])
        self.assertAlmostEqual(max(g.diagnostic["dimensions_mm"]), 100, places=1)
        rapport = json.loads((g.dossier / "rapport.json").read_text(encoding="utf-8"))
        self.assertEqual(rapport["moteur"]["utilise"], "catalogue")
        self.assertEqual(rapport["moteur"]["objet"], "tabouret")

    def test_objet_hors_catalogue_en_demo_donne_une_forme_generique_signalee(self):
        g = Generation.objects.create(session_key="s", texte="Un support de moteur")
        taches._executer(g.pk)
        g.refresh_from_db()
        self.assertEqual(g.statut, Generation.Statut.TERMINE)
        self.assertIn("hors catalogue", g.avertissement)

    @mock.patch("generateur.views.taches.lancer")
    def test_api_refuse_le_catalogue_pour_un_objet_inconnu(self, _lancer):
        with override_settings(TEXTE3D={**REGLAGES, "MODE": "pointe"}):
            rep = self.client.post(reverse("generateur:generations"),
                                   json.dumps({"texte": "un support de moteur", "moteur": "catalogue"}),
                                   content_type="application/json")
            self.assertEqual(rep.status_code, 400)
            self.assertIn("catalogue", rep.json()["erreur"])
            ok = self.client.post(reverse("generateur:generations"),
                                  json.dumps({"texte": "une chaise", "moteur": "catalogue", "fermeture": "forte"}),
                                  content_type="application/json")
            self.assertEqual(ok.status_code, 202)
            self.assertEqual(ok.json()["fermeture"], "forte")
            mauvais = self.client.post(reverse("generateur:generations"),
                                       json.dumps({"texte": "une chaise", "fermeture": "enorme"}),
                                       content_type="application/json")
            self.assertEqual(mauvais.status_code, 400)
