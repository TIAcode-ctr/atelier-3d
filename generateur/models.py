import uuid

from django.conf import settings
from django.db import models


class Generation(models.Model):
    """Une demande « texte → objet 3D » et son résultat."""

    class Statut(models.TextChoices):
        ATTENTE = "attente", "En attente"
        EN_COURS = "en_cours", "En cours"
        TERMINE = "termine", "Terminé"
        ERREUR = "erreur", "Erreur"

    class Qualite(models.TextChoices):
        RAPIDE = "rapide", "Rapide"
        STANDARD = "standard", "Standard"
        HAUTE = "haute", "Haute définition"

    class Rendu(models.TextChoices):
        SURFACE = "surface", "Surface Point-E"
        POISSON = "poisson", "Surface rapide (Poisson)"
        POINTS = "points", "Nuage de points"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    session_key = models.CharField(max_length=40, db_index=True, blank=True)

    # Ce que la personne a écrit, en français : seul texte jamais affiché.
    texte = models.CharField("Description", max_length=300)
    # Texte transmis au modèle. Usage purement interne : il n'apparaît dans
    # aucune page, aucune réponse JSON ni l'administration.
    prompt_interne = models.TextField(editable=False, blank=True)

    qualite = models.CharField(max_length=10, choices=Qualite.choices, default=Qualite.RAPIDE)
    rendu = models.CharField(max_length=10, choices=Rendu.choices, default=Rendu.SURFACE)
    fidelite = models.FloatField(default=3.0)
    graine = models.PositiveBigIntegerField(default=7)
    taille_mm = models.PositiveSmallIntegerField("Dimension maximale (mm)", default=50)
    modele_ajuste = models.BooleanField(default=False)
    moteur = models.CharField(max_length=10, default="auto")            # auto | ia | catalogue (demandé)
    moteur_utilise = models.CharField(max_length=10, blank=True)        # ia | catalogue (réel)
    fermeture = models.CharField(max_length=10, default="normale")      # aucune | normale | forte
    # Mode de couleur appliqué : auto, brut, texte, perso (voir services/couleurs.py).
    couleur_mode = models.CharField(max_length=10, default="auto")
    couleur_hex = models.CharField(max_length=7, blank=True)
    note_couleur = models.CharField(max_length=200, blank=True)
    version_fichiers = models.PositiveIntegerField(default=0)   # change à chaque recoloration (cache)

    statut = models.CharField(max_length=10, choices=Statut.choices, default=Statut.ATTENTE, db_index=True)
    progression = models.PositiveSmallIntegerField(default=0)
    etape = models.CharField(max_length=120, blank=True)
    erreur = models.TextField(blank=True)
    avertissement = models.CharField(max_length=300, blank=True)
    # Étapes réelles : [{"cle", "nom", "statut", "duree", "detail"}]
    etapes = models.JSONField(default=list, blank=True)
    # Contrôle du maillage : sommets, faces, fermé, dimensions en mm…
    diagnostic = models.JSONField(default=dict, blank=True)

    a_maillage = models.BooleanField(default=False)
    nb_points = models.PositiveIntegerField(default=0)
    nb_faces = models.PositiveIntegerField(default=0)
    duree_secondes = models.FloatField(default=0)

    cree_le = models.DateTimeField(auto_now_add=True)
    termine_le = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-cree_le"]
        verbose_name = "génération"
        verbose_name_plural = "générations"

    def __str__(self):
        return f"{self.texte[:50]} ({self.get_statut_display()})"

    # --- Fichiers -----------------------------------------------------------
    @property
    def dossier(self):
        return settings.MEDIA_ROOT / "objets" / str(self.id)

    def _url(self, nom):
        return f"{settings.MEDIA_URL}objets/{self.id}/{nom}?v={self.version_fichiers}"

    @property
    def peut_recolorer(self):
        return self.statut == self.Statut.TERMINE and (self.dossier / "source.npz").exists()

    @property
    def url_ply(self):
        return self._url("objet.ply") if self.statut == self.Statut.TERMINE else ""

    @property
    def url_glb(self):
        if self.statut == self.Statut.TERMINE and self.a_maillage:
            return self._url("objet.glb")
        return ""

    @property
    def fichiers(self):
        """Fichiers téléchargeables : [{nom, url, aide}]."""
        if self.statut != self.Statut.TERMINE:
            return []
        liste = [{"nom": "Tout en un (ZIP)", "url": self._url("export.zip"),
                  "aide": "Tous les fichiers ci-dessous + le rapport"}]
        if self.a_maillage:
            liste += [
                {"nom": "STL en millimètres", "url": self._url("objet_mm.stl"), "aide": "Impression 3D (trancheur)"},
                {"nom": "GLB", "url": self._url("objet.glb"), "aide": "Visualiseurs, réalité augmentée"},
                {"nom": "URDF", "url": self._url("objet.urdf"), "aide": "Robotique (à utiliser avec objet_m.stl du ZIP)"},
                {"nom": "PLY", "url": self._url("objet.ply"), "aide": "Surface colorée"},
            ]
        else:
            liste.append({"nom": "Nuage de points (PLY)", "url": self._url("objet.ply"), "aide": "Points colorés"})
        liste.append({"nom": "Rapport (JSON)", "url": self._url("rapport.json"), "aide": "Paramètres et contrôles"})
        return liste

    @property
    def en_cours(self):
        return self.statut in (self.Statut.ATTENTE, self.Statut.EN_COURS)
