"""Prépare les images de détection pour YOLO : un ou plusieurs billets par image, avec leurs boîtes.

Le dataset ne contient qu'un billet par image et aucune boîte. On fabrique donc les images :
- les billets viennent du dataset : scans entiers, et billets découpés par GrabCut sur les photos
  dont la zone trouvée a bien la forme d'un billet ;
- ils sont redimensionnés, tournés, éclairés différemment et collés, séparés ou superposés,
  sur trois sortes de fonds : fonds fabriqués (bois, tissu, tapis, carrelage...), morceaux de fond
  pris sur les vraies photos, et vraies photos qui gardent leur propre billet ;
- la boîte de chaque billet est connue puisque c'est nous qui le plaçons.

Les images d'entraînement et de validation utilisent le train du dataset (même séparation 85 / 15 %
que le CNN de la section 5). Les images de test utilisent uniquement le test du dataset.

Lancement : python preparer_yolo.py      (environ 4 min, résultat dans donnees_yolo/)
"""
import json
import os
import shutil
import time

import cv2
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from outils_billets import (GRAINE, charger_image, decouper, lister_images, masque_grabcut,
                            nettoyer, plausible, racine_dataset)

SORTIE = 'donnees_yolo'
NOMBRE = {'train': 600, 'val': 100, 'test': 200}
CACHE = os.path.join(SORTIE, 'masques_grabcut.npz')


# ---------- billets et fonds disponibles ----------

def masques_grabcut(images):
    # GrabCut nettoyé sur toutes les images (gardé en cache : c'est l'étape la plus longue)
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return [d[str(i)] for i in range(len(images))]
    masques = Parallel(n_jobs=-1, prefer='threads')(delayed(lambda im: nettoyer(masque_grabcut(im)))(im)
                                                    for im in images)
    np.savez_compressed(CACHE, **{str(i): m for i, m in enumerate(masques)})
    return masques


def sources(indices, images, masques, infos):
    # billets à coller (par classe), vraies photos avec leur billet, morceaux de fond réels
    billets = {c: [] for c in range(4)}
    photos, bandes = [], []
    for i in indices:
        img, m, c = images[i], masques[i], infos[i]['classe']
        h, w = img.shape[:2]
        part = m.mean() / 255
        if infos[i]['source'] == 'web/scan' and part >= 0.9 and 1.5 <= max(h, w) / min(h, w) <= 2.7:
            billets[c].append(img if w >= h else cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))   # scan = billet entier
        elif 0.08 < part < 0.9 and plausible(m):
            billets[c].append(decouper(img, m)[0])
            if infos[i]['source'] == 'photo':
                photos.append((img, m, c))
                bande = plus_grande_bande(img, m)
                if bande is not None:
                    bandes.append(bande)
    return billets, photos, bandes


def plus_grande_bande(img, m):
    # plus grand morceau de la photo qui ne touche pas le billet (à gauche, à droite, en haut ou en bas)
    x, y, bw, bh = cv2.boundingRect(m)
    h, w = img.shape[:2]
    morceaux = [img[:, :max(x - 5, 0)], img[:, x + bw + 5:], img[:max(y - 5, 0)], img[y + bh + 5:]]
    morceaux = [b for b in morceaux if min(b.shape[:2]) >= 80]
    return max(morceaux, key=lambda b: b.shape[0] * b.shape[1]) if morceaux else None


# ---------- fabrication d'une image ----------

def fond_fabrique(rng, h, w):
    sorte = rng.integers(6)
    bruit = rng.normal(0, 1, (h, w, 1))
    if sorte == 0:      # papier ou table claire
        f = rng.uniform(190, 240) + rng.integers(-10, 10, 3) + 6 * bruit
    elif sorte == 1:    # fond sombre
        f = rng.uniform(25, 70) + rng.integers(-10, 10, 3) + 8 * bruit
    elif sorte == 2:    # bois : bandes brunes
        bandes = np.sin(np.linspace(0, rng.uniform(20, 60), h))[:, None, None] * rng.uniform(10, 25)
        f = np.array([40, 90, 140]) * rng.uniform(0.6, 1.3) + bandes + 10 * bruit
    elif sorte == 3:    # tissu uni
        f = rng.integers(50, 210, 3) + 25 * cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (5, 5), 0)[..., None]
    elif sorte == 4:    # tapis : grain fin et taches
        grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (3, 3), 0)
        taches = cv2.resize(rng.normal(0, 1, (h // 32 + 1, w // 32 + 1)), (w, h), interpolation=cv2.INTER_CUBIC)
        f = rng.integers(110, 210, 3) * np.array([0.85, 0.95, 1.0]) + (35 * grain + 12 * taches)[..., None]
    else:               # carrelage : joints réguliers
        f = rng.integers(120, 230, 3) + 5 * bruit
        pas = rng.integers(60, 140)
        f[::pas] = f[::pas] * 0.6
        f[:, ::pas] = f[:, ::pas] * 0.6
        f = cv2.GaussianBlur(f.astype(np.float32), (3, 3), 0)
    f = np.broadcast_to(f, (h, w, 3)).astype(np.float32)
    lumiere = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(1.0, 1.15), w if rng.random() < 0.5 else h)
    lumiere = lumiere[None, :, None] if lumiere.size == w else lumiere[:, None, None]
    return np.clip(f * lumiere, 0, 255).astype(np.uint8)


def tourner(billet, longueur, angle):
    # billet redimensionné (grand côté = longueur), tourné, avec son masque
    s = longueur / max(billet.shape[:2])
    b = cv2.resize(billet, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = b.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    W, H = int(h * abs(M[0, 1]) + w * abs(M[0, 0])), int(h * abs(M[0, 0]) + w * abs(M[0, 1]))
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    return cv2.warpAffine(b, M, (W, H)), cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (W, H))


def coller(fond, ids, b, m, x0, y0, k, rng):
    # ombre portée légère, puis billet collé ; ids garde le numéro du billet visible en chaque pixel
    H, W = m.shape
    plein = np.zeros(ids.shape, np.uint8)
    plein[y0:y0 + H, x0:x0 + W] = m
    d = rng.integers(3, 10)
    ombre = cv2.GaussianBlur(cv2.warpAffine(plein, np.float32([[1, 0, d], [0, 1, d]]), plein.shape[::-1]), (21, 21), 0)
    fond[:] = (fond * (1 - 0.35 * ombre[..., None] / 255)).astype(np.uint8)
    zone = fond[y0:y0 + H, x0:x0 + W]
    zone[m > 127] = b[m > 127]
    ids[plein > 127] = k


def fabriquer(rng, billets, photos, bandes):
    t = rng.random()
    if t < 0.3 and photos:                   # vraie photo qui garde son billet
        img, m, c = photos[rng.integers(len(photos))]
        fond, ids = img.copy(), (m > 127).astype(np.int32)
        classes, aires = [c], [int(ids.sum())]
        n, sorte = int(rng.integers(0, 3)), 'photo réelle'
    else:
        h, w = [(384, 512), (512, 384), (512, 512)][rng.integers(3)]
        if t < 0.55 and bandes:              # morceau de fond d'une vraie photo
            fond = cv2.resize(bandes[rng.integers(len(bandes))], (w, h), interpolation=cv2.INTER_CUBIC)
            sorte = 'fond réel'
        else:
            fond, sorte = fond_fabrique(rng, h, w), 'fond fabriqué'
        ids = np.zeros((h, w), np.int32)
        classes, aires = [], []
        n = int(rng.choice([0, 1, 2, 3, 4], p=[0.05, 0.15, 0.35, 0.28, 0.17]))
    h, w = fond.shape[:2]
    superposes = rng.random() < 0.3
    for _ in range(n):
        c = int(rng.integers(4))
        billet = billets[c][rng.integers(len(billets[c]))]
        billet = np.clip(billet * rng.uniform(0.7, 1.2) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        longueur = rng.uniform(0.3, 0.6) * max(h, w) * (0.75 if n >= 3 else 1.0)
        angle = rng.choice([0, 90]) + rng.normal(0, 10) if rng.random() < 0.6 else rng.uniform(0, 180)
        b, m = tourner(billet, longueur, angle)
        if m.shape[0] >= h or m.shape[1] >= w:
            s = 0.95 * min(h / m.shape[0], w / m.shape[1])
            b, m = tourner(billet, longueur * s, angle)
        k = len(classes) + 1
        for _ in range(40):
            x0, y0 = int(rng.integers(0, w - m.shape[1] + 1)), int(rng.integers(0, h - m.shape[0] + 1))
            dessous = ids[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m > 127]
            if not superposes and (dessous > 0).any():
                continue
            # chaque billet déjà posé doit rester visible à au moins 50 %
            caches = np.bincount(dessous, minlength=k)[1:]
            if all((ids == j + 1).sum() - caches[j] >= 0.5 * aires[j] for j in range(len(aires))):
                coller(fond, ids, b, m, x0, y0, k, rng)
                classes.append(c)
                aires.append(int((m > 127).sum()))
                break
    # retouches globales : flou, bruit, compression JPEG
    if rng.random() < 0.2:
        fond = cv2.GaussianBlur(fond, (5, 5), 0)
    if rng.random() < 0.3:
        fond = np.clip(fond + rng.normal(0, rng.uniform(3, 10), fond.shape), 0, 255).astype(np.uint8)
    boites = []
    for j, c in enumerate(classes):
        x, y, bw, bh = cv2.boundingRect((ids == j + 1).astype(np.uint8))
        boites.append([c, x, y, bw, bh])
    return fond, boites, {'fond': sorte, 'superposés': bool(superposes and len(classes) >= 2)}


# ---------- écriture au format YOLO ----------

def ecrire(split, n, rng, billets, photos, bandes):
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(SORTIE, d, split), exist_ok=True)
    resume = {}
    for i in range(n):
        img, boites, infos = fabriquer(rng, billets, photos, bandes)
        nom = f'{split}_{i:04d}'
        h, w = img.shape[:2]
        cv2.imwrite(os.path.join(SORTIE, 'images', split, nom + '.jpg'), img,
                    [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])
        with open(os.path.join(SORTIE, 'labels', split, nom + '.txt'), 'w') as f:
            for c, x, y, bw, bh in boites:            # une seule classe pour YOLO : « billet » (0)
                f.write(f'0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n')
        resume[nom] = {'boites': boites, **infos}
    with open(os.path.join(SORTIE, f'boites_{split}.json'), 'w', encoding='utf-8') as f:
        json.dump(resume, f, ensure_ascii=False)
    return resume


if __name__ == '__main__':
    t0 = time.time()
    for d in ('images', 'labels'):
        shutil.rmtree(os.path.join(SORTIE, d), ignore_errors=True)
    os.makedirs(SORTIE, exist_ok=True)

    infos = lister_images(racine_dataset())
    images = [charger_image(x['chemin']) for x in infos]
    masques = masques_grabcut(images)
    print(f'{len(images)} images chargées et segmentées ({time.time() - t0:.0f} s)')

    i_train = np.array([i for i, x in enumerate(infos) if x['split'] == 'train'])
    i_test = [i for i, x in enumerate(infos) if x['split'] == 'test']
    y_train = np.array([infos[i]['classe'] for i in i_train])
    i_tr, i_val = train_test_split(np.arange(len(i_train)), test_size=0.15, stratify=y_train, random_state=GRAINE)

    rng = np.random.default_rng(GRAINE)
    for split, indices in [('train', i_train[i_tr]), ('val', i_train[i_val]), ('test', i_test)]:
        billets, photos, bandes = sources(indices, images, masques, infos)
        resume = ecrire(split, NOMBRE[split], rng, billets, photos, bandes)
        nb = [len(v['boites']) for v in resume.values()]
        print(f"{split:5s} : {len(resume)} images, {sum(nb)} billets "
              f"(billets sources par classe : {[len(billets[c]) for c in range(4)]}, "
              f"vraies photos : {len(photos)}, morceaux de fond : {len(bandes)})")

    with open(os.path.join(SORTIE, 'billets.yaml'), 'w', encoding='utf-8') as f:
        f.write(f"path: {os.path.abspath(SORTIE)}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"names:\n  0: billet\n")
    print(f'terminé en {time.time() - t0:.0f} s')
