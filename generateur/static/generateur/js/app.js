// Interface : formulaire, suivi de la génération, galerie et commandes du visualiseur.
import { Viewer } from './viewer.js';

const $ = (sel, racine = document) => racine.querySelector(sel);
const $$ = (sel, racine = document) => [...racine.querySelectorAll(sel)];

const reduireMouvement = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const config = JSON.parse($('#config-app').textContent);
let creations = JSON.parse($('#donnees-creations').textContent);
let courante = null;         // id de l'objet affiché
let suivi = null;            // { id, minuteur }

const el = {
  form: $('#formulaire'),
  texte: $('#texte'),
  compteur: $('#compteur'),
  erreurChamp: $('#erreur-champ'),
  bouton: $('#bouton-generer'),
  couleurHex: $('#couleur_hex'),
  recolorer: $('#bouton-recolorer'),
  taille: $('#taille'),
  tailleValeur: $('#taille-valeur'),
  etapes: $('#etapes'),
  controle: $('#controle'),
  controleListe: $('#controle-liste'),
  listeDl: $('#liste-dl'),
  fidelite: $('#fidelite'),
  fideliteValeur: $('#fidelite-valeur'),
  graine: $('#graine'),
  de: $('#bouton-de'),
  progression: $('#progression'),
  progressionBarre: $('#progression-barre'),
  progressionEtape: $('#progression-etape'),
  progressionPct: $('#progression-pct'),
  galerie: $('#galerie'),
  galerieVide: $('#galerie-vide'),
  stage: $('#stage-canvas'),
  vide: $('#stage-vide'),
  legende: $('#legende'),
  legendeTitre: $('#legende-titre'),
  legendeInfo: $('#legende-info'),
  legendeNote: $('#legende-note'),
  telechargements: $('#telechargements'),
  rotation: $('#btn-rotation'),
  vue: $('#btn-vue'),
  plein: $('#btn-plein'),
  stageCadre: $('#stage'),
};

const viewer = new Viewer(el.stage, { reduireMouvement });
if (reduireMouvement) {
  el.rotation.setAttribute('aria-pressed', 'false');
}

// --- Utilitaires ------------------------------------------------------------------
const jeton = () => $('input[name=csrfmiddlewaretoken]', el.form).value;

async function api(url, options = {}) {
  const rep = await fetch(url, {
    ...options,
    headers: { 'Content-Type': 'application/json', 'X-CSRFToken': jeton(), ...(options.headers || {}) },
    credentials: 'same-origin',
  });
  let corps = {};
  try { corps = await rep.json(); } catch { /* corps vide */ }
  if (!rep.ok) throw Object.assign(new Error(corps.erreur || 'Une erreur est survenue.'), { statut: rep.status });
  return corps;
}

function depuis(iso) {
  const sec = Math.round((new Date(iso) - Date.now()) / 1000);
  const f = new Intl.RelativeTimeFormat('fr', { numeric: 'auto' });
  const abs = Math.abs(sec);
  if (abs < 60) return "à l'instant";
  if (abs < 3600) return f.format(Math.round(sec / 60), 'minute');
  if (abs < 86400) return f.format(Math.round(sec / 3600), 'hour');
  return f.format(Math.round(sec / 86400), 'day');
}

const nombre = (n) => new Intl.NumberFormat('fr-FR').format(n);

const miniatures = {
  lire: (id) => { try { return localStorage.getItem('miniature:' + id); } catch { return null; } },
  ecrire: (id, url) => { try { localStorage.setItem('miniature:' + id, url); } catch { /* quota */ } },
  effacer: (id) => { try { localStorage.removeItem('miniature:' + id); } catch { /* ignoré */ } },
};

// --- Saisie ----------------------------------------------------------------------------
function ajusterTexte() {
  el.texte.style.height = 'auto';
  el.texte.style.height = Math.min(el.texte.scrollHeight, 220) + 'px';
  el.compteur.textContent = `${el.texte.value.length} / ${config.maxCaracteres}`;
  el.erreurChamp.textContent = '';
  el.texte.removeAttribute('aria-invalid');
}
el.texte.addEventListener('input', ajusterTexte);
el.texte.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); el.form.requestSubmit(); }
});

$$('.exemple').forEach((b) => b.addEventListener('click', () => {
  el.texte.value = b.dataset.texte;
  ajusterTexte();
  el.texte.focus();
}));

el.fidelite.addEventListener('input', () => { el.fideliteValeur.textContent = Number(el.fidelite.value).toFixed(1); });
el.taille.addEventListener('input', () => { el.tailleValeur.textContent = `${el.taille.value} mm`; });
el.de.addEventListener('click', () => { el.graine.value = Math.floor(Math.random() * 1_000_000); });

function erreurChamp(message) {
  el.erreurChamp.textContent = message;
  el.texte.setAttribute('aria-invalid', 'true');
  el.texte.focus();
}

// --- Génération --------------------------------------------------------------------------
el.form.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (el.bouton.disabled) return;
  const donnees = {
    texte: el.texte.value.trim(),
    qualite: $('input[name=qualite]:checked').value,
    rendu: $('input[name=rendu]:checked').value,
    fidelite: Number(el.fidelite.value),
    taille_mm: Number(el.taille.value),
    moteur: $('input[name=moteur]:checked').value,
    fermeture: $('input[name=fermeture]:checked').value,
    ...choixCouleur(),
    graine: el.graine.value === '' ? null : Number(el.graine.value),
    modele_ajuste: $('#modele_ajuste') ? $('#modele_ajuste').checked : false,
  };
  if (donnees.texte.length < 3) { erreurChamp("Décrivez l'objet en quelques mots."); return; }

  basculerOccupe(true);
  try {
    const g = await api('/api/generations/', { method: 'POST', body: JSON.stringify(donnees) });
    miseAJourCreation(g);
    suivre(g.id);
  } catch (err) {
    basculerOccupe(false);
    erreurChamp(err.message);
  }
});

function basculerOccupe(occupe) {
  el.bouton.disabled = occupe;
  el.bouton.classList.toggle('est-occupe', occupe);
  $('.bouton__texte', el.bouton).textContent = occupe ? 'Création en cours' : "Générer l'objet";
  el.stageCadre.classList.toggle('est-occupe', occupe);
  viewer.definirOccupe(occupe);
  if (occupe) {
    el.progression.hidden = false;
    el.controle.hidden = true;
    afficherProgression({ progression: 2, etape: "File d'attente", etapes: [] });
  }
}

function afficherProgression(g) {
  const pct = Math.max(2, Math.min(100, g.progression || 0));
  el.progressionBarre.style.width = pct + '%';
  el.progressionBarre.parentElement.setAttribute('aria-valuenow', pct);
  el.progressionEtape.textContent = g.etape || 'Création';
  el.progressionPct.textContent = pct + ' %';
  rendreEtapes(g.etapes || []);
}

const ICONES = { attente: '○', en_cours: '▶', fait: '✓', echec: '✗', ignore: '–' };
const LIBELLES = { attente: 'à venir', en_cours: 'en cours', fait: 'terminée', echec: 'échec', ignore: 'ignorée' };

function rendreEtapes(etapes) {
  el.etapes.replaceChildren();
  for (const e of etapes) {
    const li = document.createElement('li');
    li.className = 'etape';
    li.dataset.statut = e.statut;
    const icone = document.createElement('span');
    icone.className = 'etape__icone';
    icone.setAttribute('aria-hidden', 'true');
    icone.textContent = ICONES[e.statut] || '○';
    const nom = document.createElement('span');
    nom.className = 'etape__nom';
    nom.textContent = e.nom;
    const sr = document.createElement('span');
    sr.className = 'sr';
    sr.textContent = ` (${LIBELLES[e.statut] || ''})`;
    nom.appendChild(sr);
    const meta = document.createElement('span');
    meta.className = 'etape__meta';
    const morceaux = [];
    if (e.detail) morceaux.push(e.detail);
    if (e.duree !== null && e.duree !== undefined) morceaux.push(`${e.duree.toFixed(1).replace('.', ',')} s`);
    meta.textContent = morceaux.join(' · ');
    li.append(icone, nom, meta);
    el.etapes.appendChild(li);
  }
}

const oui = (v) => (v ? 'Oui' : 'Non');
const mm = (v) => new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 1 }).format(v);

function rendreControle(g) {
  const d = g.diagnostic || {};
  el.controleListe.replaceChildren();
  if (!d.dimensions_mm) { el.controle.hidden = true; return; }
  const lignes = [
    ['Dimensions', `${d.dimensions_mm.map(mm).join(' × ')} mm`],
    ['Surface fermée', oui(d.ferme)],
    ['Volume valide', oui(d.volume_valide)],
    ['Sommets / faces', `${nombre(d.sommets)} / ${nombre(d.faces)}`],
  ];
  if (d.volume_mm3) lignes.push(['Volume', `${mm(d.volume_mm3 / 1000)} cm³`]);
  for (const [k, v] of lignes) {
    const dt = document.createElement('dt'); dt.textContent = k;
    const dd = document.createElement('dd'); dd.textContent = v;
    if (k === 'Surface fermée' || k === 'Volume valide') dd.dataset.ok = String(v === 'Oui');
    el.controleListe.append(dt, dd);
  }
  el.controle.hidden = false;
}

function rendreTelechargements(g) {
  el.listeDl.replaceChildren();
  for (const f of g.fichiers || []) {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = f.url;
    a.download = '';
    const nom = document.createElement('span'); nom.textContent = f.nom;
    const aide = document.createElement('small'); aide.textContent = f.aide;
    a.append(nom, aide);
    li.appendChild(a);
    el.listeDl.appendChild(li);
  }
  el.telechargements.hidden = !(g.fichiers || []).length;
  el.telechargements.open = false;
}

function suivre(id) {
  arreterSuivi();
  basculerOccupe(true);
  const interroger = async () => {
    try {
      const g = await api(`/api/generations/${id}/`);
      miseAJourCreation(g);
      if (g.statut === 'termine') {
        arreterSuivi();
        basculerOccupe(false);
        await afficher(g.id);
      } else if (g.statut === 'erreur') {
        arreterSuivi();
        basculerOccupe(false);
        afficherProgression(g);
        erreurChamp(g.erreur || 'La génération a échoué.');
      } else {
        afficherProgression(g);
      }
    } catch (err) {
      if (err.statut === 404) { arreterSuivi(); basculerOccupe(false); }
      // Autres erreurs réseau : on réessaie au prochain tour.
    }
  };
  suivi = { id, minuteur: setInterval(interroger, 1200) };
  interroger();
}

function arreterSuivi() {
  if (suivi) { clearInterval(suivi.minuteur); suivi = null; }
}

// --- Affichage de l'objet ----------------------------------------------------------------
async function afficher(id, { garderVue = false } = {}) {
  const g = creations.find((c) => c.id === id);
  if (!g || g.statut !== 'termine') return;
  courante = id;
  rendreGalerie();
  el.recolorer.hidden = !g.peut_recolorer;
  try {
    await viewer.charger(g.url_ply, { garderVue });
  } catch (err) {
    erreurChamp(err.message);
    return;
  }
  el.vide.hidden = true;
  el.legende.hidden = false;
  el.legendeTitre.textContent = g.texte;
  const forme = g.rendu === 'surface'
    ? `Surface de ${nombre(g.nb_faces)} faces`
    : `Nuage de ${nombre(g.nb_points)} points`;
  const taille = g.rendu === 'surface' && g.taille_mm ? ` · ${g.taille_mm} mm` : '';
  const moteur = g.moteur_utilise === 'catalogue' ? ' · forme paramétrique' : g.moteur_utilise === 'ia' ? ' · IA Point-E' : '';
  el.legendeInfo.textContent = (g.duree ? `${forme}${taille} · créé en ${Math.round(g.duree)} s` : forme + taille) + moteur;
  const note = [g.avertissement, g.note_couleur].filter(Boolean).join(' ');
  el.legendeNote.textContent = note;
  el.legendeNote.hidden = !note;

  rendreTelechargements(g);
  rendreControle(g);
  if (!suivi) {
    // Rappel des étapes réelles (avec durées) de l'objet affiché.
    el.progression.hidden = !(g.etapes || []).length;
    afficherProgression({ ...g, progression: 100, etape: 'Objet prêt' });
  }

  // La miniature est prise une fois la révélation terminée.
  if (!miniatures.lire(id)) {
    setTimeout(() => {
      if (courante === id) { miniatures.ecrire(id, viewer.capturer()); rendreGalerie(); }
    }, reduireMouvement ? 120 : 900);
  }
}

// --- Galerie ---------------------------------------------------------------------------------
function miseAJourCreation(g) {
  const i = creations.findIndex((c) => c.id === g.id);
  if (i === -1) creations.unshift(g); else creations[i] = g;
  rendreGalerie();
}

function libelleStatut(g) {
  if (g.statut === 'termine') return depuis(g.cree_le);
  if (g.statut === 'erreur') return 'Échec';
  return 'En cours…';
}

function rendreGalerie() {
  el.galerie.replaceChildren();
  el.galerieVide.hidden = creations.length > 0;
  for (const g of creations) {
    const li = document.createElement('li');
    li.className = 'creation' + (g.id === courante ? ' est-active' : '') + (g.statut === 'erreur' ? ' est-erreur' : '');

    const ouvrir = document.createElement('button');
    ouvrir.type = 'button';
    ouvrir.className = 'creation__ouvrir';
    ouvrir.disabled = g.statut !== 'termine';
    ouvrir.addEventListener('click', () => afficher(g.id));

    const vignette = document.createElement('span');
    vignette.className = 'creation__vignette';
    const mini = miniatures.lire(g.id);
    if (mini) {
      const img = document.createElement('img');
      img.src = mini; img.alt = ''; img.width = 56; img.height = 56;
      vignette.appendChild(img);
    }

    const corps = document.createElement('span');
    corps.className = 'creation__corps';
    const titre = document.createElement('span');
    titre.className = 'creation__titre';
    titre.textContent = g.texte;
    const meta = document.createElement('span');
    meta.className = 'creation__meta';
    meta.textContent = libelleStatut(g);
    corps.append(titre, meta);

    ouvrir.append(vignette, corps);

    const suppr = document.createElement('button');
    suppr.type = 'button';
    suppr.className = 'creation__suppr';
    suppr.setAttribute('aria-label', `Supprimer « ${g.texte} »`);
    suppr.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
    suppr.addEventListener('click', () => supprimer(g.id));

    li.append(ouvrir, suppr);
    el.galerie.appendChild(li);
  }
}

async function supprimer(id) {
  try { await api(`/api/generations/${id}/`, { method: 'DELETE' }); } catch { return; }
  creations = creations.filter((c) => c.id !== id);
  miniatures.effacer(id);
  if (suivi && suivi.id === id) { arreterSuivi(); basculerOccupe(false); }
  if (courante === id) {
    courante = null;
    viewer.vider();
    el.vide.hidden = false;
    el.legende.hidden = true;
    el.telechargements.hidden = true;
    el.controle.hidden = true;
    el.progression.hidden = true;
    el.recolorer.hidden = true;
  }
  rendreGalerie();
}

// --- Couleur ----------------------------------------------------------------------------------
function choixCouleur() {
  const mode = $('input[name=couleur_mode]:checked').value;
  return mode === 'perso' ? { couleur_mode: mode, couleur_hex: el.couleurHex.value } : { couleur_mode: mode };
}

function marquerNuance() {
  const actif = $('input[name=couleur_mode]:checked').value === 'perso' ? el.couleurHex.value.toLowerCase() : null;
  $$('.pastille-couleur').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.hex === actif)));
}

$$('.pastille-couleur').forEach((b) => b.addEventListener('click', () => {
  el.couleurHex.value = b.dataset.hex;
  $('input[name=couleur_mode][value=perso]').checked = true;
  marquerNuance();
}));
el.couleurHex.addEventListener('input', () => {
  $('input[name=couleur_mode][value=perso]').checked = true;
  marquerNuance();
});
$$('input[name=couleur_mode]').forEach((r) => r.addEventListener('change', marquerNuance));

el.recolorer.addEventListener('click', async () => {
  if (!courante || el.recolorer.disabled) return;
  const id = courante;
  el.recolorer.disabled = true;
  const texte = el.recolorer.textContent;
  el.recolorer.textContent = 'Recoloration…';
  try {
    const g = await api(`/api/generations/${id}/couleurs/`, { method: 'POST', body: JSON.stringify(choixCouleur()) });
    miniatures.effacer(id);
    miseAJourCreation(g);
    await afficher(id, { garderVue: true });
  } catch (err) {
    erreurChamp(err.message);
  } finally {
    el.recolorer.disabled = false;
    el.recolorer.textContent = texte;
  }
});

// --- Commandes du visualiseur ---------------------------------------------------------------
el.rotation.addEventListener('click', () => {
  viewer.definirRotation(!viewer.rotationActive);
  el.rotation.setAttribute('aria-pressed', String(viewer.rotationActive));
});
el.rotation.setAttribute('aria-pressed', String(viewer.rotationActive));

el.vue.addEventListener('click', () => viewer.reinitialiserVue());

el.plein.addEventListener('click', () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else el.stageCadre.requestFullscreen?.();
});

$$('input[name=matiere]').forEach((r) => r.addEventListener('change', () => viewer.definirMode(r.value)));

// --- Démarrage ---------------------------------------------------------------------------------
ajusterTexte();
marquerNuance();
rendreGalerie();
const enCours = creations.find((c) => c.statut === 'attente' || c.statut === 'en_cours');
const derniere = creations.find((c) => c.statut === 'termine');
if (enCours) suivre(enCours.id);
else if (derniere) afficher(derniere.id);
