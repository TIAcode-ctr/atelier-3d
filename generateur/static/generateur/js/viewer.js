// Visualiseur 3D : plateau tournant, éclairage de studio, surfaces et nuages de points.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const ORANGE = 0xff7a1a;
const TAILLE_CIBLE = 2.0;           // plus grande dimension de l'objet affiché
const DUREE_REVELATION = 650;       // ms

const adoucir = (p) => 1 - Math.pow(1 - p, 3);

function textureHalo(couleur) {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d');
  const d = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  d.addColorStop(0, couleur.replace('A', '0.9'));
  d.addColorStop(0.5, couleur.replace('A', '0.25'));
  d.addColorStop(1, couleur.replace('A', '0'));
  g.fillStyle = d;
  g.fillRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class Viewer {
  constructor(conteneur, { reduireMouvement = false } = {}) {
    this.conteneur = conteneur;
    this.reduireMouvement = reduireMouvement;
    this.mode = 'couleurs';
    this.occupe = false;
    this.objet = null;          // { groupe, type, geo, ... }
    this.debutRevelation = 0;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    // Pas de tone mapping : les couleurs du modèle s'affichent telles quelles (ACES les délave).
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.domElement.setAttribute('aria-label', 'Visualiseur 3D de l\'objet');
    conteneur.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 2.6;
    this.controls.maxDistance = 18;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03;   // reste au-dessus du plateau
    this.controls.autoRotate = !reduireMouvement;
    this.controls.autoRotateSpeed = 1.4;
    this.controls.enablePan = false;

    this._environnement();
    this._lumieres();
    this._decor();
    this._placeholder();
    this.reinitialiserVue(true);

    this.observateur = new ResizeObserver(() => this._redimensionner());
    this.observateur.observe(conteneur);
    this._redimensionner();

    this.horloge = new THREE.Clock();
    this._boucle = this._boucle.bind(this);
    this.renderer.setAnimationLoop(this._boucle);
  }

  // --- Mise en scène --------------------------------------------------------
  _environnement() {
    // Studio virtuel : reflets doux et volume sur les matières.
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    // L'intensité se règle par matière (envMapIntensity) : three r160 n'a pas de réglage global.
    pmrem.dispose();
  }

  _lumieres() {
    this.scene.add(new THREE.HemisphereLight(0xe4ecff, 0x1c3057, 0.4));

    // Lumière principale : seule à projeter une ombre (douce, sur le plateau).
    const principale = new THREE.DirectionalLight(0xfff0e0, 2.1);
    principale.position.set(3.5, 6, 4);
    principale.castShadow = true;
    principale.shadow.mapSize.set(2048, 2048);
    const cam = principale.shadow.camera;
    cam.left = cam.bottom = -3.2;
    cam.right = cam.top = 3.2;
    cam.near = 1;
    cam.far = 18;
    principale.shadow.bias = -0.0005;
    principale.shadow.normalBias = 0.02;
    principale.shadow.radius = 5;
    this.scene.add(principale);

    const contre = new THREE.DirectionalLight(0x8fb8ff, 0.9);
    contre.position.set(-4.5, 3, -4);
    this.scene.add(contre);

    const chaude = new THREE.DirectionalLight(ORANGE, 0.7);
    chaude.position.set(-3, 1.2, 3.5);
    this.scene.add(chaude);
  }

  _decor() {
    const decor = new THREE.Group();

    const disque = new THREE.Mesh(
      new THREE.CylinderGeometry(2.35, 2.35, 0.08, 120),
      new THREE.MeshStandardMaterial({ color: 0x0b2147, roughness: 0.7, metalness: 0.2, envMapIntensity: 0.15 })
    );
    disque.position.y = -0.04;
    disque.receiveShadow = true;
    decor.add(disque);

    // Liseré orange : l'élément signature du plateau.
    const lisere = new THREE.Mesh(
      new THREE.RingGeometry(2.3, 2.37, 160),
      new THREE.MeshBasicMaterial({ color: ORANGE, side: THREE.DoubleSide })
    );
    lisere.rotation.x = -Math.PI / 2;
    lisere.position.y = 0.003;
    decor.add(lisere);
    this.lisere = lisere;

    for (const [r, o] of [[1.55, 0.22], [0.8, 0.16]]) {
      const anneau = new THREE.Mesh(
        new THREE.RingGeometry(r, r + 0.012, 128),
        new THREE.MeshBasicMaterial({ color: 0x6f95d6, transparent: true, opacity: o, side: THREE.DoubleSide })
      );
      anneau.rotation.x = -Math.PI / 2;
      anneau.position.y = 0.002;
      decor.add(anneau);
    }

    const halo = new THREE.Mesh(
      new THREE.PlaneGeometry(8, 8),
      new THREE.MeshBasicMaterial({
        map: textureHalo('rgba(255,122,26,A)'), transparent: true, opacity: 0.55,
        blending: THREE.AdditiveBlending, depthWrite: false,
      })
    );
    halo.rotation.x = -Math.PI / 2;
    halo.position.y = -0.06;
    decor.add(halo);
    this.halo = halo;

    const ombre = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ map: textureHalo('rgba(2,8,20,A)'), transparent: true, depthWrite: false, opacity: 0.5 })
    );
    ombre.rotation.x = -Math.PI / 2;
    ombre.position.y = 0.006;
    ombre.scale.setScalar(2.6);
    decor.add(ombre);
    ombre.visible = false;
    this.ombre = ombre;

    this.scene.add(decor);
  }

  _placeholder() {
    // Icosaèdre en fil de fer affiché tant qu'aucun objet n'est chargé.
    this.fantome = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.75, 1),
      new THREE.MeshBasicMaterial({ color: ORANGE, wireframe: true, transparent: true, opacity: 0.55 })
    );
    this.fantome.position.y = 1.15;
    this.scene.add(this.fantome);
  }

  _redimensionner() {
    const l = Math.max(this.conteneur.clientWidth, 1);
    const h = Math.max(this.conteneur.clientHeight, 1);
    this.renderer.setSize(l, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.camera.aspect = l / h;
    this.camera.updateProjectionMatrix();
  }

  _boucle() {
    if (document.hidden) return;
    const dt = this.horloge.getDelta();
    const t = this.horloge.elapsedTime;

    if (this.fantome.visible) {
      this.fantome.rotation.y += dt * (this.occupe ? 2.4 : 0.5);
      this.fantome.rotation.x += dt * (this.occupe ? 1.2 : 0.18);
      this.fantome.position.y = 1.15 + Math.sin(t * 1.4) * 0.05;
    }
    // Le plateau « respire » pendant le calcul.
    const pulsation = this.occupe ? 0.55 + 0.45 * Math.sin(t * 4) : 0.55;
    this.halo.material.opacity = 0.35 + 0.35 * pulsation;

    if (this.objet && this.debutRevelation) {
      const p = Math.min((performance.now() - this.debutRevelation) / DUREE_REVELATION, 1);
      const e = adoucir(p);
      this.objet.groupe.scale.setScalar(0.88 + 0.12 * e);
      this.objet.groupe.traverse((o) => {
        if (o.material && 'opacity' in o.material && o.userData.opaciteFinale !== undefined) {
          o.material.opacity = o.userData.opaciteFinale * e;
        }
      });
      if (p >= 1) {
        this.debutRevelation = 0;
        this.objet.groupe.traverse((o) => {
          if (o.material && o.userData.opaciteFinale === 1) {
            o.material.transparent = false;
            o.material.opacity = 1;
            o.material.needsUpdate = true;
          }
        });
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  // --- Chargement ---------------------------------------------------------------
  charger(url, { garderVue = false } = {}) {
    return new Promise((resolve, reject) => {
      new PLYLoader().load(
        url,
        (geo) => {
          try { this._afficher(geo, garderVue); resolve(); } catch (e) { reject(e); }
        },
        undefined,
        () => reject(new Error("Le fichier 3D n'a pas pu être chargé."))
      );
    });
  }

  _afficher(geo, garderVue = false) {
    this.vider();

    geo.computeBoundingBox();
    const boite = geo.boundingBox;
    const taille = boite.getSize(new THREE.Vector3());
    const plusGrande = Math.max(taille.x, taille.y, taille.z) || 1;
    const echelle = TAILLE_CIBLE / plusGrande;
    geo.translate(-(boite.min.x + boite.max.x) / 2, -boite.min.y, -(boite.min.z + boite.max.z) / 2);
    geo.scale(echelle, echelle, echelle);

    // PLYLoader convertit déjà les couleurs sRVB du fichier en espace linéaire.
    const couleurs = geo.getAttribute('color');

    const groupe = new THREE.Group();
    const objet = { groupe, geo, aCouleurs: !!couleurs, type: geo.index ? 'surface' : 'points' };

    if (objet.type === 'surface') {
      geo.computeVertexNormals();
      objet.maille = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ envMapIntensity: 0.55 }));
      objet.fils = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
        color: ORANGE, wireframe: true, transparent: true, opacity: 0.5, depthWrite: false,
      }));
      objet.maille.castShadow = true;
      groupe.add(objet.maille, objet.fils);
    } else {
      const n = geo.getAttribute('position').count;
      const rayon = 0.55 * Math.sqrt(8 / n);
      const sphere = new THREE.SphereGeometry(1, 10, 8);
      const inst = new THREE.InstancedMesh(sphere, new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.05, envMapIntensity: 0.55 }), n);
      const m = new THREE.Matrix4();
      const pos = geo.getAttribute('position');
      const couleursOrigine = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        m.makeScale(rayon, rayon, rayon).setPosition(pos.getX(i), pos.getY(i), pos.getZ(i));
        inst.setMatrixAt(i, m);
        if (couleurs) {
          couleursOrigine[i * 3] = couleurs.getX(i);
          couleursOrigine[i * 3 + 1] = couleurs.getY(i);
          couleursOrigine[i * 3 + 2] = couleurs.getZ(i);
        } else {
          couleursOrigine.set([0.85, 0.88, 0.95], i * 3);
        }
      }
      inst.instanceColor = new THREE.InstancedBufferAttribute(couleursOrigine.slice(), 3);
      inst.castShadow = true;
      objet.inst = inst;
      objet.couleursOrigine = couleursOrigine;
      groupe.add(inst);
    }

    this.objet = objet;
    this.scene.add(groupe);
    this.fantome.visible = false;
    this.ombre.visible = true;

    // Ombre portée et vue : calées sur l'empreinte de l'objet.
    const empreinte = Math.max(taille.x, taille.z) * echelle;
    this.ombre.scale.setScalar(Math.max(1.6, empreinte * 1.7));

    this.definirMode(this.mode);
    if (!garderVue) this.reinitialiserVue();

    if (!this.reduireMouvement && !garderVue) {
      this.debutRevelation = performance.now();
      groupe.scale.setScalar(0.88);
      groupe.traverse((o) => {
        if (o.material && 'opacity' in o.material) {
          o.userData.opaciteFinale = o.material.transparent ? o.material.opacity : 1;
          o.material.transparent = true;
          o.material.opacity = 0;
        }
      });
    }
  }

  vider() {
    if (!this.objet) return;
    this.scene.remove(this.objet.groupe);
    this.objet.groupe.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    });
    this.objet = null;
    this.debutRevelation = 0;
    this.fantome.visible = true;
    this.ombre.visible = false;
  }

  // --- Réglages d'affichage ------------------------------------------------------
  definirMode(mode) {
    this.mode = mode;
    const o = this.objet;
    if (!o) return;
    const opaciteMaille = (mat) => { mat.transparent = this.debutRevelation > 0; };

    if (o.type === 'surface') {
      const mat = o.maille.material;
      o.fils.visible = mode === 'fil';
      if (mode === 'couleurs' && o.aCouleurs) {
        mat.vertexColors = true; mat.color.set(0xffffff); mat.roughness = 0.48; mat.metalness = 0.03;
      } else if (mode === 'fil') {
        mat.vertexColors = false; mat.color.set(0x0d2650); mat.roughness = 0.9; mat.metalness = 0;
      } else {
        mat.vertexColors = false; mat.color.set(0xe8edf6); mat.roughness = 0.82; mat.metalness = 0;
      }
      mat.side = THREE.DoubleSide;
      mat.needsUpdate = true;
      opaciteMaille(mat);
    } else {
      const inst = o.inst;
      const attr = inst.instanceColor;
      if (mode === 'couleurs') {
        attr.array.set(o.couleursOrigine);
        inst.material.color.set(0xffffff);
      } else {
        attr.array.fill(1);
        inst.material.color.set(mode === 'fil' ? ORANGE : 0xe8edf6);
      }
      attr.needsUpdate = true;
    }
  }

  definirRotation(actif) { this.controls.autoRotate = actif; }
  get rotationActive() { return this.controls.autoRotate; }
  definirOccupe(occupe) { this.occupe = occupe; }

  reinitialiserVue(immediat = false) {
    const haut = this.objet ? 1.0 : 1.15;
    this.controls.target.set(0, haut, 0);
    const portrait = this.conteneur.clientHeight > this.conteneur.clientWidth;
    const distance = portrait ? 12.5 : 9.6;
    this.camera.position.set(distance * 0.58, haut + distance * 0.30, distance * 0.80);
    this.controls.update();
  }

  // Miniature carrée (pour la galerie).
  capturer(cote = 200) {
    this.renderer.render(this.scene, this.camera);
    const src = this.renderer.domElement;
    const s = Math.min(src.width, src.height);
    const c = document.createElement('canvas');
    c.width = c.height = cote;
    c.getContext('2d').drawImage(src, (src.width - s) / 2, (src.height - s) / 2, s, s, 0, 0, cote, cote);
    return c.toDataURL('image/jpeg', 0.78);
  }

  detruire() {
    this.renderer.setAnimationLoop(null);
    this.observateur.disconnect();
    this.vider();
    this.renderer.dispose();
  }
}
