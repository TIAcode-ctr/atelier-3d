from django.contrib import admin

from .models import Generation


@admin.register(Generation)
class GenerationAdmin(admin.ModelAdmin):
    list_display = ("texte", "statut", "qualite", "rendu", "duree_secondes", "cree_le")
    list_filter = ("statut", "qualite", "rendu")
    search_fields = ("texte",)
    # Le texte interne transmis au modèle n'est volontairement pas exposé.
    exclude = ("prompt_interne",)
    readonly_fields = ("id", "session_key", "cree_le", "termine_le", "duree_secondes", "etapes", "diagnostic")
