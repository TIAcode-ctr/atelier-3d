"""
Réglages Django de l'application « Texte vers 3D ».

Presque tout se règle par variables d'environnement (voir README.md).
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _bool(nom, defaut):
    return os.getenv(nom, str(defaut)).strip().lower() in {"1", "true", "oui", "yes"}


SECRET_KEY = os.getenv(
    "DJANGO_SECRET_KEY",
    "dev-uniquement-changez-moi-en-production-0123456789abcdef",
)
DEBUG = _bool("DJANGO_DEBUG", True)
ALLOWED_HOSTS = [h for h in os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h]
CSRF_TRUSTED_ORIGINS = [o for o in os.getenv("DJANGO_CSRF_ORIGINS", "").split(",") if o]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "generateur",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
        # Les générations tournent dans un thread : on laisse SQLite patienter.
        "OPTIONS": {"timeout": 30},
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "fr-fr"
TIME_ZONE = "Africa/Abidjan"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# Sessions : une personne retrouve ses créations sans créer de compte.
SESSION_COOKIE_AGE = 60 * 60 * 24 * 90

# ---------------------------------------------------------------------------
# Réglages propres au générateur 3D
# ---------------------------------------------------------------------------
TEXTE3D = {
    # "pointe" : vrai modèle Point-E (installation complète requise).
    # "demo"   : formes procédurales pour tester l'interface sans IA ni GPU.
    "MODE": os.getenv("TEXTE3D_MODE", "pointe"),
    # "auto" choisit le GPU s'il existe, sinon le processeur (beaucoup plus lent).
    "DEVICE": os.getenv("TEXTE3D_DEVICE", "auto"),
    # Checkpoint produit par le module 5 du notebook : point_e_meilleur_ajustement.pt
    # (contient la couche de sortie ajustée, pas tout le modèle).
    "POIDS_AJUSTES": Path(os.getenv("TEXTE3D_POIDS_AJUSTES", BASE_DIR / "modeles" / "point_e_meilleur_ajustement.pt")),
    # Le modèle ajusté a appris sur des chaises : hors de ce domaine, aucune garantie.
    "DOMAINE_AJUSTE": [m.strip() for m in os.getenv(
        "TEXTE3D_DOMAINE_AJUSTE", "chaise,fauteuil,tabouret,siège,siege,banc,chair,stool").split(",") if m.strip()],
    # Dossier du notebook (manifest.json, donnees.npz) pour « manage.py evaluer_modele ».
    "ATELIER_DIR": Path(os.getenv("TEXTE3D_ATELIER_DIR", BASE_DIR / "atelier_pointe")),
    "TAILLE_MM_DEFAUT": 50,
    # Part des couleurs du nuage de points dans celles du maillage (0 = modèle de surface seul).
    "COULEURS_MELANGE": float(os.getenv("TEXTE3D_COULEURS_MELANGE", "0.5")),
    "GRAINE_MAX": 2**32 - 1,
    # Axe « haut » des objets produits par Point-E : "z" (défaut) ou "y".
    # Si les objets apparaissent couchés, essayez l'autre valeur.
    "AXE_HAUT": os.getenv("TEXTE3D_AXE_HAUT", "z"),
    "TRADUCTEUR": os.getenv("TEXTE3D_TRADUCTEUR", "Helsinki-NLP/opus-mt-fr-en"),
    "MAX_CARACTERES": 200,
    # Nombre de points et finesse du maillage selon la qualité choisie.
    # pas : nombre d'étapes de débruitage par modèle (1 valeur = 1 024 points ;
    # 2 valeurs = avec suréchantillonneur, 4 096 points). Moins de pas = plus rapide.
    "QUALITES": {
        # grille : finesse du maillage Point-E (SDF) ; profondeur : finesse de Poisson (Open3D).
        # catalogue : résolution des formes paramétriques ; fermeture : grille de fermeture des trous.
        "rapide": {"pas": (32,), "grille": 48, "profondeur": 6, "catalogue": 96, "fermeture": {"resolution": 80}},
        "standard": {"pas": (64,), "grille": 64, "profondeur": 7, "catalogue": 128, "fermeture": {"resolution": 96}},
        "haute": {"pas": (64, 64), "grille": 112, "profondeur": 8, "catalogue": 160, "fermeture": {"resolution": 128}},
    },
    # Rayon de fermeture (en voxels, pour une grille de 96) : combien de largeur de fente on comble.
    "FERMETURE_RAYONS": {"aucune": 0, "normale": 2, "forte": 5, "maximale": 9},
    # Calcul en demi-précision sur GPU : plus rapide. Mettre 0 si l'objet semble dégradé.
    "FP16": os.getenv("TEXTE3D_FP16", "1").strip().lower() in {"1", "true", "oui", "yes"},
    # Charge les modèles au démarrage du serveur pour que la 1re génération soit rapide.
    "PRECHARGER": os.getenv("TEXTE3D_PRECHARGER", "1").strip().lower() in {"1", "true", "oui", "yes"},
}

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "loggers": {"generateur": {"handlers": ["console"], "level": "INFO"}},
}

# ---------------------------------------------------------------------------
# Déploiement (Render, conteneur, serveur derrière un proxy HTTPS)
# ---------------------------------------------------------------------------
# Render fournit le nom d'hôte public dans cette variable : on l'autorise et on
# fait confiance à son origine pour le jeton CSRF, sans réglage manuel.
RENDER_EXTERNAL_HOSTNAME = os.getenv("RENDER_EXTERNAL_HOSTNAME", "").strip()
if RENDER_EXTERNAL_HOSTNAME:
    if RENDER_EXTERNAL_HOSTNAME not in ALLOWED_HOSTS:
        ALLOWED_HOSTS.append(RENDER_EXTERNAL_HOSTNAME)
    _origine_render = f"https://{RENDER_EXTERNAL_HOSTNAME}"
    if _origine_render not in CSRF_TRUSTED_ORIGINS:
        CSRF_TRUSTED_ORIGINS.append(_origine_render)

if not DEBUG:
    # Render termine le TLS : Django doit savoir que la requête d'origine est HTTPS.
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    # Fichiers statiques servis par Gunicorn via WhiteNoise (pas de Nginx).
    MIDDLEWARE.insert(1, "whitenoise.middleware.WhiteNoiseMiddleware")
    STORAGES = {
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {"BACKEND": "whitenoise.storage.CompressedStaticFilesStorage"},
    }
