import random
import re

from django import forms
from django.conf import settings

from .models import Generation
from .services import couleurs


class CouleurForm(forms.Form):
    """Choix de couleur, commun à la génération et à la recoloration."""
    couleur_mode = forms.ChoiceField(choices=[(m, m) for m in couleurs.MODES], required=False)
    couleur_hex = forms.CharField(required=False)

    def clean_couleur_mode(self):
        return self.cleaned_data.get("couleur_mode") or "auto"

    def clean(self):
        donnees = super().clean()
        mode, valeur = donnees.get("couleur_mode"), (donnees.get("couleur_hex") or "").strip()
        if mode == "perso":
            if not couleurs.RE_HEX.match(valeur):
                self.add_error("couleur_hex", "Choisissez une couleur valide (#rrggbb).")
        else:
            valeur = ""
        donnees["couleur_hex"] = valeur
        return donnees


class GenerationForm(CouleurForm):
    texte = forms.CharField(strip=True)
    moteur = forms.ChoiceField(choices=[("auto", "auto"), ("ia", "ia"), ("catalogue", "catalogue")], required=False)
    fermeture = forms.ChoiceField(choices=[("aucune", "aucune"), ("normale", "normale"), ("forte", "forte"), ("maximale", "maximale")],
                                  required=False)
    qualite = forms.ChoiceField(choices=Generation.Qualite.choices, initial="rapide", required=False)
    rendu = forms.ChoiceField(choices=Generation.Rendu.choices, initial="surface", required=False)
    fidelite = forms.FloatField(min_value=1.0, max_value=8.0, initial=3.0, required=False)
    graine = forms.IntegerField(min_value=0, max_value=settings.TEXTE3D["GRAINE_MAX"], required=False)
    taille_mm = forms.IntegerField(min_value=1, max_value=500, required=False)
    modele_ajuste = forms.BooleanField(required=False)

    def clean_texte(self):
        texte = self.cleaned_data["texte"]
        # Retire les caractères de contrôle et réduit les espaces multiples.
        texte = re.sub(r"[\x00-\x1f\x7f]+", " ", texte)
        texte = re.sub(r"\s+", " ", texte).strip()
        maxi = settings.TEXTE3D["MAX_CARACTERES"]
        if len(texte) < 3:
            raise forms.ValidationError("Décrivez l'objet en quelques mots.")
        if len(texte) > maxi:
            raise forms.ValidationError(f"Description trop longue ({maxi} caractères au maximum).")
        if not re.search(r"[^\W\d_]{2,}", texte):
            raise forms.ValidationError("Utilisez des mots pour décrire l'objet.")
        return texte

    def clean_qualite(self):
        return self.cleaned_data.get("qualite") or Generation.Qualite.RAPIDE

    def clean_rendu(self):
        return self.cleaned_data.get("rendu") or Generation.Rendu.SURFACE

    def clean_fidelite(self):
        return self.cleaned_data.get("fidelite") or 3.0

    def clean_moteur(self):
        return self.cleaned_data.get("moteur") or "auto"

    def clean_fermeture(self):
        return self.cleaned_data.get("fermeture") or "normale"

    def clean_taille_mm(self):
        return self.cleaned_data.get("taille_mm") or settings.TEXTE3D["TAILLE_MM_DEFAUT"]

    def clean_graine(self):
        graine = self.cleaned_data.get("graine")
        return random.randint(0, 999_999) if graine is None else graine
