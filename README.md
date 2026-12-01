# Atelier 3D — du texte français à l'objet 3D

Application Django qui reprend le notebook **« Atelier IA et Robotique »** (Point-E, Cap3D, Objaverse) :

1. la personne décrit un objet **en français** ;
2. le texte est traduit en anglais **en coulisses** (le texte anglais n'est jamais affiché, ni renvoyé par l'API, ni visible dans l'administration) ;
3. Point-E génère un nuage de points, puis le modèle SDF le transforme en **surface lisse et colorée** ;
4. l'objet s'affiche dans un visualiseur 3D (rotation, zoom, matières, plein écran) ;
5. il se télécharge en **STL** (impression 3D, en millimètres), **GLB**, **URDF** (robotique), **PLY**, avec un **rapport JSON** et une archive **ZIP**.

Interface en orange et bleu marine, adaptée au téléphone.

## Ce qui est vérifié, et ce qui ne l'est pas

- **Vérifié** : l'application Django, l'API, la base de données, la reconstruction de Poisson (Open3D), la mise à l'échelle, le diagnostic, les exports STL/GLB/URDF/ZIP, la lecture du checkpoint (avec un faux modèle), les mesures Chamfer, le visualiseur et l'interface (68 tests automatisés + captures en navigateur), y compris le catalogue (340 objets, 2720 variantes) et la fermeture des trous
- **Non exécuté** : le chemin Point-E réel (téléchargement des poids, génération, marching cubes). Le code reprend les sections 4 et 8 du notebook et a été comparé au code source de Point-E à la révision `fc8a607`, mais il n'a pas tourné ici faute d'accès aux poids. Faites un premier essai (voir « Dépannage ») avant de le présenter.

## Installation (Windows, PowerShell)

```powershell
cd texte3d
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) PyTorch — choisissez UNE ligne
pip install torch --index-url https://download.pytorch.org/whl/cu121   # carte NVIDIA
pip install torch                                                      # sans GPU (très lent)

# 2) Le reste (ATTENDEZ la fin de chaque installation, ne l'interrompez pas)
pip install -r requirements.txt

# 3) Base de données
python manage.py migrate

# 4) (Recommandé) télécharger les modèles une fois pour toutes (~1 Go)
python manage.py precharger_modeles
```

Sous Linux/macOS : `source .venv/bin/activate` à la place de la ligne `Activate.ps1`.

> Si `import torch` échoue (`WinError 127`), l'installation de torch a été interrompue : `pip uninstall -y torch torchvision`, supprimez le dossier `.venv\Lib\site-packages\torch`, puis réinstallez `torch torchvision` depuis le même index.

## Lancement

```powershell
python manage.py runserver --noreload
```

Ouvrez <http://127.0.0.1:8000>. L'option `--noreload` évite de charger les modèles deux fois.

### Mode démonstration (sans IA, sans GPU)

Pour tester l'interface seulement : seul le **catalogue** est utilisé (voir plus bas), un objet hors catalogue donne une forme générique signalée. **Ce n'est pas Point-E** ; un bandeau « Mode démonstration » le rappelle.

```powershell
$env:TEXTE3D_MODE = "demo"
python manage.py runserver --noreload
```

## Réglages (variables d'environnement)

| Variable | Rôle | Défaut |
|---|---|---|
| `TEXTE3D_MODE` | `pointe` (vrai modèle) ou `demo` | `pointe` |
| `TEXTE3D_DEVICE` | `auto`, `cuda` ou `cpu` | `auto` |
| `TEXTE3D_AXE_HAUT` | axe « haut » de Point-E : `z` ou `y` | `z` |
| `TEXTE3D_POIDS_AJUSTES` | chemin de `point_e_meilleur_ajustement.pt` | `modeles/point_e_meilleur_ajustement.pt` |
| `TEXTE3D_COULEURS_MELANGE` | part du nuage de points dans les couleurs de la surface (0 à 1) | `0.5` |
| `TEXTE3D_DOMAINE_AJUSTE` | mots du domaine d'entraînement | `chaise,fauteuil,tabouret,siège,banc,chair,stool` |
| `TEXTE3D_ATELIER_DIR` | dossier du notebook (pour `evaluer_modele`) | `atelier_pointe` |
| `DJANGO_DEBUG` | `0` en production | `1` |
| `DJANGO_SECRET_KEY` | clé secrète (obligatoire en production) | valeur de développement |
| `DJANGO_ALLOWED_HOSTS` | hôtes autorisés, séparés par des virgules | `localhost,127.0.0.1` |

### Utiliser le modèle ajusté de l'atelier

Copiez le checkpoint produit par le **module 5** du notebook :

```
atelier_pointe/point_e_meilleur_ajustement.pt   →   texte3d/modeles/point_e_meilleur_ajustement.pt
```

Une case « Utiliser le modèle ajusté en atelier » apparaît alors dans les réglages. Ce fichier ne contient que la couche de sortie ajustée : l'application charge d'abord les poids officiels de Point-E, puis remplace cette couche (comme `charger_version('adapte')` dans le notebook). Elle refuse un fichier d'un autre format ou ajusté pour un autre modèle.

Le modèle ajusté a appris sur des **chaises** : pour un autre objet, un avertissement s'affiche (mots du domaine réglables avec `TEXTE3D_DOMAINE_AJUSTE`).

## Exports, contrôle et robotique

À chaque génération, l'archive **ZIP** contient :

| Fichier | Contenu |
|---|---|
| `objet_mm.stl` | maillage en **millimètres**, z vers le haut, posé sur z = 0 : pour un trancheur |
| `objet_m.stl`, `objet.urdf` | maillage en mètres + fichier URDF (visuel + collision approchée par une boîte) pour ROS/Gazebo |
| `objet.glb` | GLB en mètres, y vers le haut (visualiseurs, réalité augmentée) |
| `objet.ply` | surface colorée (ce que lit le visualiseur) |
| `nuage.ply`, `nuage.npz` | nuage de points brut |
| `rapport.json` | paramètres, étapes chronométrées, contrôles (jamais la traduction) |

La taille réelle (10 à 200 mm) fixe la plus grande dimension du STL et de l'URDF. Pour ROS, transférez `objet.urdf` et `objet_m.stl` ensemble et adaptez le chemin relatif en URI `package://`.

La fiche **Contrôle de l'objet** indique les dimensions, si la surface est fermée, si le volume est valide, le nombre de faces et le volume. Un volume fermé n'est qu'un prérequis : il ne garantit ni résistance, ni tolérances, ni imprimabilité. Une pièce mécanique doit être vérifiée en CAO avant usage.

Formes de surface :
- **Surface** : maillage lisse calculé par le modèle SDF de Point-E (marching cubes), puis nettoyé et lissé ;
- **Surface rapide** : reconstruction de **Poisson** (Open3D, processeur), méthode du module 6.11 : plus brute, mais très rapide ;
- **Nuage de points** : aucune surface.

Si la méthode choisie échoue, l'autre est essayée, puis le nuage de points est affiché avec un message : un résultat partiel n'est jamais présenté comme réussi.

## Formes parfaites : catalogue et fermeture des trous

Point-E 40M ne produit que 1 024 points (4 096 en haute définition) : ses formes sont approximatives, avec des creux et des parties manquantes. Deux outils complémentaires, choisis dans le bloc **Méthode** :

**Catalogue** (formes paramétriques) : des objets décrits par des champs de distance (primitives arrondies, raccords fondus), puis extraits par marching cubes. Le résultat est **lisse, fermé, d'une seule pièce, sans trou ni pièce flottante**, et prêt en moins d'une seconde, sans GPU. Objets historiques : chaise, fauteuil, tabouret (et de bar), table (ronde, carrée, 3 ou 4 pieds), table basse, bureau, canapé, lit, étagère, armoire, lampe, lampadaire, vase, tasse, bol, verre, bouteille, boîte, sphère, robot, robot à roues, bras robotique, commode, table de nuit, banc, pouf, coffre, miroir, horloge, plante, écran, chaise de bureau, buffet, casserole.

Le catalogue compte désormais **340 objets** (34 formes historiques + 306 ajoutées) :

- **Mobilier (50)** : bibliothèque, vitrine, dressoir, meuble TV, meuble à chaussures, console, secrétaire, casier, coffre-fort, bureau d'angle, bureau debout, table à langer, chaise longue, chaise haute, chaise pliable, fauteuil inclinable, canapé d'angle, canapé 2 places, canapé 3 places, tabouret bas, lit double, lit superposé, berceau, matelas, paravent, portemanteau, guéridon, banquette, banc public, chaise empilable, chaise enfant, transat, hamac, vaisselier, semainier, chiffonnier, meuble d'entrée, meuble d'angle, desserte, table de dehors, table pliante, table bistrot, lit enfant, lit banquette, tête de lit, sommier, penderie, vestiaire, comptoir, étagère murale.
- **Cuisine (60)** : assiette, assiette creuse, soucoupe, plateau, carafe, pichet, théière, cafetière, poêle, faitout, saladier, passoire, planche à découper, rouleau à pâtisserie, couteau, fourchette, cuillère, spatule, louche, verre à pied, flûte, chope, bocal, pot de confiture, boîte de conserve, thermos, bouilloire, grille-pain, balance de cuisine, mixeur, égouttoir, seau, arrosoir, entonnoir, poivrier, salière, moutardier, huilier, vinaigrier, sucrier, ramequin, cocotte, sauteuse, wok, marmite, poissonnière, couscoussier, planche à fromage, râpe, presse-ail, ouvre-bouteille, tire-bouchon, décapsuleur, emporte-pièce, moule à gâteau, soupière, gobelet jetable, gobelet de voyage, gobelet en carton, gobelet carton blanc.
- **Électronique et bureau (39)** : ordinateur portable, clavier, souris, imprimante, enceinte, casque, micro, webcam, appareil photo, caméra, téléphone, tablette, télévision, radio, projecteur, lampe de bureau, lampion, ventilateur, climatiseur, chargeur, multiprise, scanner, photocopieur, fax, modem, routeur, disque dur externe, clé USB, moniteur, manette, console de jeu, platine vinyle, amplificateur, table de mixage, pied de micro, ring light, trépied photo, drone, GPS.
- **Outils (30)** : marteau, tournevis, clé à molette, pince, scie, perceuse, niveau, mètre ruban, échelle, escabeau, caisse à outils, étau, rouleau de peinture, pinceau, brouette, visseuse, meuleuse, ponceuse, scie circulaire, scie sauteuse, rabot, ciseau à bois, serre-joint, maillet, burin, lime, mèche, équerre, réglet, compas.
- **Jardin (20)** : pot de fleurs, jardinière, arbre, buisson, balancelle, tondeuse, pelle, râteau, barbecue, parasol, haie, potager, serre, composteur, abri de jardin, nichoir, mangeoire à oiseaux, fontaine, treillis, pergola.
- **Salle de bain (21)** : lavabo, baignoire, douche, toilettes, bidet, meuble vasque, porte-serviettes, brosse à dents, savon, poubelle, balance, colonne de douche, paroi de douche, armoire de toilette, étagère de salle de bain, distributeur de savon, gobelet à dents, brosse à cheveux, sèche-cheveux, tabouret de bain, rideau de douche.
- **Sacs et accessoires (27)** : valise, sac à dos, sac à main, cartable, portefeuille, parapluie, chapeau, casquette, lunettes, montre, cintre, ceinture, besace, sacoche, sac banane, cabas, panier, pochette, étui à lunettes, porte-clés, cravate, nœud papillon, foulard, écharpe, gants, fourreau de téléphone, coque Android.
- **Chaussures et textile (16)** : chaussure, basket, botte, pantoufle, tapis, coussin, sandale, tong, mocassin, escarpin, bottine, chausson, chaussette, pyjama, chemise, robe.
- **Jouets (28)** : ballon, jeu de construction, ours en peluche, voiture jouet, train jouet, avion jouet, bateau jouet, toupie, puzzle, dés, poupée, figurine, cerf-volant, ballon de basket, raquette, club de golf, batte de baseball, jeu de dames, jeu d'échecs, cartes à jouer, yoyo, cerceau, corde à sauter, skateboard, camion de pompiers, grue jouet, tracteur jouet, pelleteuse jouet.
- **Véhicules (15)** : voiture, camion, bus, vélo, trottinette, moto, scooter, quad, tracteur, pelleteuse, grue, ambulance, benne, taxi, fourgon.

Le texte règle quelques paramètres : « ronde », « carrée », « haute », « petite », « large », « élancé », « trois pieds », « avec accoudoirs », « de bar ». Ce n'est **pas de l'IA générative** : c'est un générateur à règles, utile quand l'objet est dans la liste ; l'interface indique « forme paramétrique » ou « IA Point-E » sous l'objet. Chaque variante est contrôlée automatiquement (solide fermé, une seule pièce).

**Fermeture des trous** (pour les objets IA) : le maillage et le nuage de points sont posés dans une grille de voxels ; une dilatation referme les fentes, le remplissage comble l'intérieur, puis le marching cubes extrait un solide continu et lisse (couleurs conservées). Largeurs de fente comblées, mesurées sur une sphère d'essai :

| Niveau | Fente comblée (part de la taille de l'objet) |
|---|---|
| Normale | jusqu'à environ 4 % |
| Forte | jusqu'à environ 8 % |
| Maximale | jusqu'à environ 16 % |

Au-delà, ou quand une zone entière manque, le creux reste : **on ne peut pas inventer la matière que le modèle n'a pas générée**. La « Surface rapide » (Poisson) comble mieux les grandes ouvertures ; pour un objet du catalogue, privilégiez le catalogue. La fermeture épaissit légèrement les parties fines, et l'objet est ensuite remis à la taille demandée.

Choix « Automatique » (défaut) : catalogue si l'objet y figure, IA sinon. Avec « Catalogue », un objet inconnu est refusé avec la liste des objets disponibles. Facultatif : `pip install fast-simplification` allège les formes du catalogue (moins de faces, même étanchéité).

## Qualité et couleur

Point-E produit des couleurs bruitées et ternes. Le bloc **Couleur** propose quatre modes :

| Mode | Effet |
|---|---|
| **Automatique** (défaut) | mélange les couleurs du modèle de surface et celles du nuage de points, supprime les taches isolées en lissant sur la surface, puis avive (saturation, contraste) |
| **Du modèle** | couleurs brutes de Point-E, sans retouche |
| **Du texte** | teinte du mot de couleur de votre description (« rouge », « bleu marine », « doré »…) ; sans mot de couleur, retour à Automatique avec un message |
| **Choisie** | une des pastilles ou n'importe quelle couleur ; les ombres et lumières d'origine sont conservées |

**Recolorer sans recalculer** : sous l'objet affiché, le bouton « Appliquer à l'objet affiché » change la couleur en une fraction de seconde, sans relancer Point-E. Les données sources de chaque création sont gardées dans `media/objets/<id>/source.npz` (hors du ZIP). Les créations antérieures à cette version n'ont pas ce fichier : il faut les relancer.

Le rendu 3D a aussi changé : couleurs affichées sans tone mapping (qui délavait), éclairage de studio avec reflets doux, ombre portée sur le plateau.

Réglage : `TEXTE3D_COULEURS_MELANGE` (0 à 1, défaut 0,5) fixe la part du nuage de points dans les couleurs de la surface. Les valeurs de lissage et d'éclat ont été vérifiées sur des données synthétiques, pas sur de vraies sorties de Point-E : si le résultat vous paraît trop vif ou trop pâle, dites-le-moi et j'ajuste.

Ce qui ne change pas : la **géométrie** reste celle de Point-E 40M (1 024 points, 4 096 en haute définition). Les couleurs et le rendu s'améliorent nettement, la forme dépend du modèle.

## Évaluer le modèle ajusté (module 6)

Après le module 5 du notebook, comparez le modèle d'origine et le modèle ajusté sur les objets de validation (distance de Chamfer, et CLIP-score si vous ne passez pas `--sans-clip`) :

```powershell
python manage.py evaluer_modele --dossier atelier_pointe --graines 11 29 --sans-clip
```

Le dossier doit contenir `manifest.json`, `donnees.npz` et `point_e_meilleur_ajustement.pt`. Le résumé est écrit dans `evaluation/benchmark.csv`. Ces résultats sont **exploratoires** : petit échantillon, et la validation a servi à choisir le checkpoint ; il faudrait un ensemble de test indépendant et un jugement humain avant de conclure.

## Accélérer la génération

1. **Vérifiez que le GPU est utilisé** : `python -c "import torch; print(torch.cuda.is_available())"` doit afficher `True`. Sinon tout tourne sur le processeur, ce qui explique l'essentiel de la lenteur (installez la version CUDA de torch et vérifiez `nvidia-smi`).
2. Gardez la finesse **Rapide** (32 pas) pour explorer, puis refaites l'objet retenu en *Standard* avec la même variante.
3. Choisissez **Surface rapide** (Poisson, processeur) ou **Nuage de points** : on saute le modèle de surface de Point-E.
4. Les modèles sont préchargés au démarrage (`TEXTE3D_PRECHARGER=0` pour désactiver) et le calcul GPU se fait en demi-précision (`TEXTE3D_FP16=0` si l'objet paraît dégradé).
5. La liste d'étapes de l'écran indique la durée de chacune et si le calcul tourne sur le GPU ou le processeur ; la console du serveur affiche les mêmes temps.

## Durées indicatives

| Machine | Standard (1 024 points) | Haute définition (4 096 points) |
|---|---|---|
| GPU NVIDIA | quelques secondes à une minute | environ 1 à 3 minutes |
| Processeur seul | plusieurs minutes | très long, déconseillé |

La première génération est plus longue : les modèles sont téléchargés puis chargés en mémoire.

## Dépannage

- **Les objets apparaissent couchés** : passez `TEXTE3D_AXE_HAUT` à `y` (même question que `CONVERTIR_Y_VERS_Z` dans le notebook). Si vous avez entraîné avec `CONVERTIR_Y_VERS_Z = True`, gardez `z`.
- **« Les dépendances d'IA ne sont pas installées »** : refaites l'étape 2 de l'installation, dans le bon environnement virtuel.
- **« Mémoire GPU insuffisante »** : choisissez la finesse *Standard*.
- **Objet affiché en nuage de points alors que « Surface » était choisie** : la reconstruction a échoué, un message l'indique ; le détail est dans la console du serveur.
- **Objet qui ne ressemble pas au texte** : Point-E produit des objets simples et approximatifs. Essayez une phrase courte et concrète (« une chaise rouge »), une autre variante, ou augmentez la fidélité au texte.
- **Les polices ne se chargent pas** : elles viennent de Google Fonts ; sans Internet, l'interface utilise les polices du système. Le visualiseur 3D, lui, est entièrement local.

## Structure du projet

```
texte3d/
├── manage.py
├── requirements.txt
├── config/                      réglages Django, URLs
├── modeles/                     (optionnel) point_e_meilleur_ajustement.pt
├── media/objets/<id>/           objets générés (objet.ply, objet.glb)
└── generateur/
    ├── models.py                Generation : texte saisi, statut, progression, fichiers
    ├── views.py, urls.py        page + API JSON
    ├── forms.py                 validation de la saisie
    ├── services/
    │   ├── traduction.py        français → anglais (interne)
    │   ├── pointe.py            Point-E : nuage de points, surface (SDF), modèle ajusté
    │   ├── checkpoint.py        lecture/validation du checkpoint du module 5
    │   ├── maillage.py          Poisson, mise à l'échelle mm, diagnostic, exports STL/GLB/URDF
    │   ├── couleurs.py          nettoyage, éclat, teinte (Automatique, Du texte, Choisie)
    │   ├── recoloration.py      recolorer un objet déjà généré, sans Point-E
    │   ├── evaluation.py        Chamfer, CLIP-score, comparaison initial / adapté
    │   ├── controles.py         domaine d'entraînement du modèle ajusté
    │   ├── taches.py            génération en arrière-plan, étapes chronométrées
    │   ├── catalogue.py         formes paramétriques parfaites (340 objets)
    │   └── fermeture.py         fermeture des trous par voxels + marching cubes
    ├── templates/generateur/    pages HTML
    ├── static/generateur/       CSS, JS, three.js (embarqué, sans CDN)
    └── tests.py
```

## API

| Méthode | URL | Rôle |
|---|---|---|
| `POST` | `/api/generations/` | lance une génération (`texte`, `qualite`, `rendu`, `fidelite`, `graine`) |
| `GET` | `/api/generations/` | liste les créations de la session |
| `GET` | `/api/generations/<id>/` | état et progression |
| `DELETE` | `/api/generations/<id>/` | supprime une création (propriétaire seulement) |

## Tests

```powershell
$env:TEXTE3D_MODE = "demo"
python manage.py test generateur
```

## Passage en production

Cette version convient à un atelier, une démonstration ou un petit serveur. Avant une mise en ligne publique :

- définir `DJANGO_DEBUG=0`, une vraie `DJANGO_SECRET_KEY` et `DJANGO_ALLOWED_HOSTS` ;
- servir `/static/` et `/media/` avec Nginx ou un autre serveur web ;
- lancer l'application avec **un seul processus** (la file de génération est interne, un calcul à la fois) ; pour plusieurs machines, remplacer `services/taches.py` par Celery ou RQ ;
- ajouter une limitation de débit et, si besoin, une authentification : la génération mobilise un GPU.

**Render** : un déploiement clé en main est décrit dans
[`DEPLOIEMENT-RENDER.md`](DEPLOIEMENT-RENDER.md) (plan gratuit, mode
démonstration/catalogue, WhiteNoise, service de `/media/`).

## Licences et données

Point-E (OpenAI), Cap3D, Objaverse et le modèle de traduction `Helsinki-NLP/opus-mt-fr-en` ont leurs propres licences. Si vous publiez des résultats issus d'un ajustement sur Objaverse, conservez le manifeste de l'atelier et citez les auteurs des objets (CC-BY). three.js est sous licence MIT (fichier `LICENSE` dans `static/generateur/vendor/three/`).
