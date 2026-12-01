from django.apps import AppConfig


class GenerateurConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "generateur"
    verbose_name = "Générateur 3D"

    def ready(self):
        import os
        import sys

        from django.conf import settings

        cfg = settings.TEXTE3D
        serveur = "runserver" in sys.argv and ("--noreload" in sys.argv or os.environ.get("RUN_MAIN") == "true")
        if serveur and cfg["MODE"] == "pointe" and cfg["PRECHARGER"]:
            from .services import taches

            taches.prechauffer()
