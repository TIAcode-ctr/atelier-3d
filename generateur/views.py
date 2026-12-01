import json

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

from .forms import CouleurForm, GenerationForm
from .models import Generation
from .services import catalogue, recoloration, taches

MAX_EN_ATTENTE = 6
MAX_GALERIE = 24


def _cle_session(request):
    if not request.session.session_key:
        request.session.create()
    return request.session.session_key


def serialiser(g):
    """Représentation JSON publique. Ne contient jamais le texte traduit."""
    return {
        "id": str(g.id),
        "texte": g.texte,
        "statut": g.statut,
        "progression": g.progression,
        "etape": g.etape,
        "erreur": g.erreur,
        "avertissement": g.avertissement,
        "moteur": g.moteur,
        "moteur_utilise": g.moteur_utilise,
        "fermeture": g.fermeture,
        "couleur_mode": g.couleur_mode,
        "couleur_hex": g.couleur_hex,
        "note_couleur": g.note_couleur,
        "peut_recolorer": g.peut_recolorer,
        "etapes": g.etapes,
        "diagnostic": g.diagnostic,
        "taille_mm": g.taille_mm,
        "fichiers": g.fichiers,
        "qualite": g.qualite,
        "rendu": ("surface" if g.a_maillage else "points") if g.statut == Generation.Statut.TERMINE else g.rendu,
        "demande": g.rendu,
        "url_ply": g.url_ply,
        "url_glb": g.url_glb,
        "nb_points": g.nb_points,
        "nb_faces": g.nb_faces,
        "duree": round(g.duree_secondes, 1),
        "cree_le": g.cree_le.isoformat(),
    }


def _verifier_orphelin(g):
    """Une génération « en cours » sans tâche vivante a été interrompue (redémarrage)."""
    if g.en_cours and not taches.est_actif(g.id):
        g.statut = Generation.Statut.ERREUR
        g.erreur = "La génération a été interrompue. Relancez-la."
        g.save(update_fields=["statut", "erreur"])


@require_http_methods(["GET"])
def index(request):
    cle = _cle_session(request)
    creations = list(Generation.objects.filter(session_key=cle)[:MAX_GALERIE])
    for g in creations:
        _verifier_orphelin(g)
    cfg = settings.TEXTE3D
    contexte = {
        "creations": [serialiser(g) for g in creations],
        "config_app": {"maxCaracteres": cfg["MAX_CARACTERES"]},
        "max_caracteres": cfg["MAX_CARACTERES"],
        "mode_demo": cfg["MODE"] == "demo",
        "modele_ajuste_disponible": cfg["MODE"] != "demo" and cfg["POIDS_AJUSTES"].exists(),
        "nuancier": [
            ("Orange", "#ff7a1a"), ("Bleu marine", "#1a3a6b"), ("Rouge", "#d62839"), ("Vert", "#2f9e5b"),
            ("Jaune", "#f2c230"), ("Rose", "#ec82aa"), ("Violet", "#7a46b4"), ("Bois", "#aa7646"),
            ("Gris", "#8d94a2"), ("Blanc", "#f1f1ec"), ("Noir", "#23262d"),
        ],
        "exemples": [
            "Une chaise rouge moderne",
            "Une table en bois avec quatre pieds ronds",
            "Un vase bleu élancé",
            "Une lampe de bureau orange",
            "Un tabouret de bar noir",
            "Une tasse blanche",
        ],
    }
    return render(request, "generateur/index.html", contexte)


@require_http_methods(["GET", "POST"])
def generations(request):
    cle = _cle_session(request)

    if request.method == "GET":
        liste = list(Generation.objects.filter(session_key=cle)[:MAX_GALERIE])
        for g in liste:
            _verifier_orphelin(g)
        return JsonResponse({"resultats": [serialiser(g) for g in liste]})

    # --- POST : nouvelle génération ------------------------------------------
    try:
        donnees = json.loads(request.body or "{}") if request.content_type == "application/json" else request.POST
    except json.JSONDecodeError:
        return JsonResponse({"erreur": "Requête illisible."}, status=400)

    form = GenerationForm(donnees)
    if not form.is_valid():
        premier = next(iter(form.errors.values()))[0]
        return JsonResponse({"erreur": premier, "champs": form.errors.get_json_data()}, status=400)

    if (d_moteur := form.cleaned_data["moteur"]) == "catalogue" and settings.TEXTE3D["MODE"] != "demo" \
            and catalogue.reconnaitre(form.cleaned_data["texte"]) is None:
        return JsonResponse({"erreur": "Cet objet n'est pas dans le catalogue (" + ", ".join(catalogue.NOMS)
                             + "). Choisissez « Automatique » ou « IA »."}, status=400)

    en_attente = Generation.objects.filter(
        statut__in=[Generation.Statut.ATTENTE, Generation.Statut.EN_COURS]
    )
    if en_attente.filter(session_key=cle).exists():
        return JsonResponse(
            {"erreur": "Une génération est déjà en cours pour vous. Patientez un instant."},
            status=409,
        )
    if en_attente.count() >= MAX_EN_ATTENTE:
        return JsonResponse(
            {"erreur": "Le serveur est très sollicité. Réessayez dans quelques minutes."},
            status=429,
        )

    d = form.cleaned_data
    ajuste = bool(d["modele_ajuste"]) and settings.TEXTE3D["POIDS_AJUSTES"].exists()
    g = Generation.objects.create(
        session_key=cle,
        texte=d["texte"],
        qualite=d["qualite"],
        rendu=d["rendu"],
        taille_mm=d["taille_mm"],
        fidelite=d["fidelite"],
        graine=d["graine"],
        modele_ajuste=ajuste,
        moteur=d["moteur"],
        fermeture=d["fermeture"],
        couleur_mode=d["couleur_mode"],
        couleur_hex=d["couleur_hex"],
        etape="En file d'attente",
    )
    taches.lancer(g.id)
    return JsonResponse(serialiser(g), status=202)


@require_http_methods(["GET", "DELETE"])
def detail(request, pk):
    cle = _cle_session(request)
    try:
        g = Generation.objects.get(pk=pk)
    except Generation.DoesNotExist:
        return JsonResponse({"erreur": "Objet introuvable."}, status=404)

    if request.method == "DELETE":
        if g.session_key != cle:
            return JsonResponse({"erreur": "Action non autorisée."}, status=403)
        taches.supprimer_fichiers(g)
        g.delete()
        return JsonResponse({"ok": True})

    _verifier_orphelin(g)
    return JsonResponse(serialiser(g))


@require_http_methods(["POST"])
def couleurs(request, pk):
    """Recolore un objet déjà généré (sans refaire le calcul de Point-E)."""
    cle = _cle_session(request)
    try:
        g = Generation.objects.get(pk=pk)
    except Generation.DoesNotExist:
        return JsonResponse({"erreur": "Objet introuvable."}, status=404)
    if g.session_key != cle:
        return JsonResponse({"erreur": "Action non autorisée."}, status=403)
    if g.statut != Generation.Statut.TERMINE:
        return JsonResponse({"erreur": "L'objet n'est pas encore prêt."}, status=409)

    try:
        donnees = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return JsonResponse({"erreur": "Requête illisible."}, status=400)
    form = CouleurForm(donnees)
    if not form.is_valid():
        premier = next(iter(form.errors.values()))[0]
        return JsonResponse({"erreur": premier}, status=400)

    try:
        recoloration.recolorer_generation(g, form.cleaned_data["couleur_mode"], form.cleaned_data["couleur_hex"])
    except FileNotFoundError:
        return JsonResponse(
            {"erreur": "Cette création date d'avant la recoloration : relancez-la pour pouvoir changer sa couleur."},
            status=409)
    except ValueError as exc:
        return JsonResponse({"erreur": str(exc)}, status=400)
    g.refresh_from_db()
    return JsonResponse(serialiser(g))
