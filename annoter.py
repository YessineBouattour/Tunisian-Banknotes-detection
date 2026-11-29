"""Annotation manuelle des masques de référence (évaluation IoU / Dice de la segmentation).

Utilisation : python annoter.py
- clic gauche : ajouter un coin du billet (4 points, ou plus si le billet est plié)
- clic droit  : retirer le dernier point
- Entrée      : valider l'image
- n           : passer l'image (billet illisible)
- Échap       : quitter (le travail déjà fait est enregistré, on peut reprendre plus tard)

Les coordonnées sont enregistrées entre 0 et 1, donc indépendantes de la taille de l'image.
"""
import glob
import json
import os

import cv2
import numpy as np

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass
import kagglehub

CLASSES = ['5dt', '10dt', '20dt', '50dt']
PAR_CLASSE = 8
SORTIE = os.path.join('annotations', 'masques_reference.json')
HAUTEUR_FENETRE = 850


def images_a_annoter(racine):
    # 8 images du train par classe, tirées au hasard (graine fixe)
    rng = np.random.default_rng(0)
    choix = []
    for c in CLASSES:
        fichiers = sorted(glob.glob(os.path.join(racine, 'train', c, '*')))
        choix += [fichiers[i] for i in sorted(rng.choice(len(fichiers), PAR_CLASSE, replace=False))]
    return choix


def annoter(chemin, num, total):
    img = cv2.imread(chemin)
    s = HAUTEUR_FENETRE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    points = []

    def souris(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow('annotation')
    cv2.setMouseCallback('annotation', souris)
    while True:
        vis = img.copy()
        if points:
            cv2.polylines(vis, [np.array(points)], len(points) > 2, (0, 255, 0), 2)
            for p in points:
                cv2.circle(vis, p, 5, (0, 0, 255), -1)
        cv2.putText(vis, f'{num}/{total}  Entree = valider, n = passer, Echap = quitter',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow('annotation', vis)
        touche = cv2.waitKey(20) & 0xFF
        if touche == 13 and len(points) >= 3:
            h, w = img.shape[:2]
            return [[x / w, y / h] for x, y in points]
        if touche == ord('n'):
            return None
        if touche == 27:
            return 'quitter'


def main():
    racine = os.path.join(kagglehub.dataset_download('majdihbibi/tunisian-banknotes'), 'Dataset')
    annotations = {}
    if os.path.exists(SORTIE):
        with open(SORTIE, encoding='utf-8') as f:
            annotations = json.load(f)
    os.makedirs(os.path.dirname(SORTIE), exist_ok=True)

    liste = images_a_annoter(racine)
    for num, chemin in enumerate(liste, start=1):
        cle = os.path.relpath(chemin, racine).replace('\\', '/')
        if cle in annotations:
            continue
        poly = annoter(chemin, num, len(liste))
        if poly == 'quitter':
            break
        annotations[cle] = poly
        with open(SORTIE, 'w', encoding='utf-8') as f:
            json.dump(annotations, f, indent=1)
    cv2.destroyAllWindows()
    faites = sum(v is not None for v in annotations.values())
    print(f'{faites} images annotées sur {len(liste)} ({SORTIE})')


if __name__ == '__main__':
    main()
