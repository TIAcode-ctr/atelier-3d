# Déploiement sur Render

Ce guide déploie l'atelier sur le plan **gratuit** de Render, en mode
**démonstration / catalogue** : le catalogue paramétrique (340 objets,
2 720 variantes) fonctionne, l'IA Point-E reste locale.

> Pourquoi pas l'IA sur Render gratuit ? Point-E + PyTorch + les poids dépassent
> 1 Go de dépendances et la RAM d'une instance gratuite (512 Mo). Le mode
> `demo` ne charge ni torch ni Point-E : le site reste rapide et tient dans
> l'instance.

## Ce qui est déjà prêt dans le dépôt

| Fichier | Rôle |
|---|---|
| `render.yaml` | Blueprint Render : service web, build, démarrage, variables |
| `requirements-render.txt` | Dépendances légères (sans torch/Point-E) |
| `config/settings.py` | Hôtes et CSRF Render automatiques, WhiteNoise, cookies sécurisés |
| `config/urls.py` | Sert `/media/` en production (pas de Nginx sur Render) |

## 1. Mettre le projet sur GitHub

Le dossier `texte3d` est la racine du dépôt (là où se trouve `manage.py`).

```powershell
cd "C:\Users\dell\Documents\Projet par défaut\texte3d"
git init
git add .
git commit -m "Atelier 3D prêt pour Render"
```

Créez ensuite un dépôt **vide** sur GitHub (par exemple `atelier-3d`), puis :

```powershell
git branch -M main
git remote add origin https://github.com/VOTRE_COMPTE/atelier-3d.git
git push -u origin main
```

Avec GitHub CLI, tout se fait en une commande :

```powershell
winget install --id GitHub.cli
gh auth login
gh repo create atelier-3d --public --source=. --remote=origin --push
```

## 2. Déployer avec le Blueprint

1. Créez un compte sur <https://render.com> et connectez GitHub.
2. **New +** → **Blueprint** → sélectionnez le dépôt `atelier-3d`.
3. Render détecte `render.yaml`, propose le service `atelier-3d`.
4. Cliquez **Apply** / **Create**.
5. Attendez la fin du build (environ 2 à 5 minutes), puis ouvrez l'URL
   `https://atelier-3d.onrender.com`.

Le build exécute :

```bash
pip install -r requirements-render.txt
python manage.py collectstatic --noinput
python manage.py migrate --noinput
```

et le service démarre avec :

```bash
gunicorn config.wsgi:application --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180
```

Un seul worker est volontaire : la file de génération est interne au processus
(un calcul à la fois).

## 3. Variables d'environnement (déjà dans `render.yaml`)

| Variable | Valeur |
|---|---|
| `DJANGO_DEBUG` | `0` |
| `DJANGO_SECRET_KEY` | générée automatiquement par Render |
| `DJANGO_ALLOWED_HOSTS` | `.onrender.com` |
| `TEXTE3D_MODE` | `demo` |
| `TEXTE3D_PRECHARGER` | `0` |
| `PYTHON_VERSION` | `3.12.8` |

`RENDER_EXTERNAL_HOSTNAME` est fournie par Render : `config/settings.py`
l'ajoute automatiquement aux hôtes autorisés et aux origines CSRF
(`https://…onrender.com`).

Pour un **domaine personnalisé**, ajoutez-le dans Render → Settings →
Custom Domains, puis complétez `DJANGO_ALLOWED_HOSTS` (séparé par des virgules)
et `DJANGO_CSRF_ORIGINS` (`https://mon-domaine.fr`).

## 4. Déploiement manuel (sans Blueprint)

Si vous préférez l'interface **New + → Web Service** :

- Runtime : **Python 3**
- Build Command :
  `pip install -r requirements-render.txt && python manage.py collectstatic --noinput && python manage.py migrate --noinput`
- Start Command :
  `gunicorn config.wsgi:application --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180`
- Health Check Path : `/`
- Ajoutez les variables du tableau ci-dessus (`DJANGO_SECRET_KEY` via
  **Generate**).

## 5. Vérifier le déploiement

```bash
curl -I https://atelier-3d.onrender.com/
```

Attendu : `HTTP/2 200`, puis la page d'accueil s'ouvre. Testez une génération
du catalogue (par exemple « un vase bleu ») : elle doit aboutir en quelques
secondes et proposer les téléchargements.

En local, on peut reproduire la configuration de production :

```powershell
$env:DJANGO_DEBUG="0"
$env:DJANGO_SECRET_KEY="une-cle-longue-et-aleatoire"
$env:DJANGO_ALLOWED_HOSTS="localhost,127.0.0.1"
$env:TEXTE3D_MODE="demo"
python manage.py collectstatic --noinput
python manage.py runserver
```

## Limites du plan gratuit

- **Mise en veille** après 15 minutes sans trafic ; la première visite suivante
  attend le redémarrage (quelques dizaines de secondes).
- **Disque éphémère** : la base SQLite et les fichiers générés (`/media/`)
  disparaissent à chaque redémarrage ou déploiement. Les créations de la
  galerie sont donc perdues après une mise en veille.
- **0,1 CPU / 512 Mo** : les formes « Haute définition » peuvent être lentes.

Pour conserver les créations :

- passer au plan payant avec un **disque persistant** monté sur `/var/data`,
  puis définir `MEDIA_ROOT` et la base SQLite sur ce disque ; ou
- utiliser une base **PostgreSQL** Render et un stockage objet (S3/R2) pour les
  fichiers. Le code sert `/media/` via Django, il suffit d'adapter
  `MEDIA_ROOT`/`STORAGES`.
