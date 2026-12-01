from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = (
        "Télécharge à l'avance les modèles (traduction, Point-E, suréchantillonneur, SDF) "
        "pour que la première génération ne soit pas longue."
    )

    def handle(self, *args, **options):
        from generateur.services import pointe, traduction

        self.stdout.write("Traduction français → anglais…")
        traduction.fr_vers_en("une table")
        moteur = pointe.obtenir_moteur()
        self.stdout.write("Point-E (modèle de base)…")
        moteur.base(False)
        self.stdout.write("Suréchantillonneur (haute définition)…")
        moteur.surechantillonneur()
        self.stdout.write("Modèle de surface (SDF)…")
        moteur.sdf()
        self.stdout.write(self.style.SUCCESS("Tous les modèles sont prêts."))
