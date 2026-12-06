"""Fonctions communes à preparer_yolo.py, entrainer_yolo.py et app.py.

Ce sont les fonctions du notebook (sections 1 à 3), avec les mêmes paramètres :
chargement des images, segmentation (K-means, Otsu, GrabCut), redressement du billet
et descripteurs (HSV, Lab, LBP, HOG).
"""
import glob
import os

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern

GRAINE = 0
CLASSES = ['5dt', '10dt', '20dt', '50dt']
NOMS = ['5 DT', '10 DT', '20 DT', '50 DT']
VALEURS = [5, 10, 20, 50]
TAILLE_MAX = 512            # côté le plus long des images chargées
TAILLE_CROP = (256, 128)    # billet redressé (largeur, hauteur)
NOYAU = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


# ---------- dataset ----------

def racine_dataset():
    # même dataset que le notebook (déjà en cache après le premier téléchargement)
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    import kagglehub
    return os.path.join(kagglehub.dataset_download('majdihbibi/tunisian-banknotes'), 'Dataset')


def lister_images(racine):
    # une entrée par image, dans le même ordre que le notebook
    lignes = []
    for p in sorted(glob.glob(os.path.join(racine, '*', '*', '*'))):
        split, classe = p.split(os.sep)[-3:-1]
        largeur, hauteur = Image.open(p).size
        source = 'photo' if max(largeur, hauteur) >= 2000 else 'web/scan'
        lignes.append({'chemin': p, 'split': split, 'classe': CLASSES.index(classe), 'source': source})
    return lignes


def charger_image(chemin, taille_max=TAILLE_MAX):
    img = cv2.imread(chemin, cv2.IMREAD_REDUCED_COLOR_4)   # lecture déjà divisée par 4
    if max(img.shape[:2]) < taille_max:
        img = cv2.imread(chemin)                            # petite image : pleine résolution
    h, w = img.shape[:2]
    s = taille_max / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


# ---------- segmentation (section 2) ----------

def score_central(masque):
    # part du masque au centre moins part sur les bords
    h, w = masque.shape
    centre = masque[h // 4: 3 * h // 4, w // 4: 3 * w // 4].mean()
    bord = np.concatenate([masque[:h // 10].ravel(), masque[-h // 10:].ravel(),
                           masque[:, :w // 10].ravel(), masque[:, -w // 10:].ravel()]).mean()
    return centre - bord


def masque_kmeans(img, k=3):
    flou = cv2.GaussianBlur(img, (7, 7), 0)
    lab = cv2.cvtColor(flou, cv2.COLOR_BGR2LAB)
    petit = cv2.resize(lab, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    Z = petit.reshape(-1, 3).astype(np.float32)
    critere = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(GRAINE)
    _, etiquettes, _ = cv2.kmeans(Z, k, None, critere, 3, cv2.KMEANS_PP_CENTERS)
    etiquettes = etiquettes.reshape(petit.shape[:2])
    meilleur = max(range(k), key=lambda j: score_central((etiquettes == j).astype(float)))
    m = (etiquettes == meilleur).astype(np.uint8) * 255
    return cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


def masque_otsu(img):
    flou = cv2.GaussianBlur(img, (7, 7), 0)
    saturation = cv2.cvtColor(flou, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, m = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m


def masque_grabcut(img, marge=0.02, iters=3):
    # calcul sur l'image réduite de moitié (4 fois plus rapide)
    petit = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = petit.shape[:2]
    rect = (int(w * marge), int(h * marge), int(w * (1 - 2 * marge)), int(h * (1 - 2 * marge)))
    m = np.zeros((h, w), np.uint8)
    cv2.setRNGSeed(GRAINE)
    cv2.grabCut(petit, m, rect, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_RECT)
    m = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


METHODES = {'kmeans': masque_kmeans, 'otsu': masque_otsu, 'grabcut': masque_grabcut}


def nettoyer(m):
    # fermeture puis ouverture, plus grande composante, trous remplis
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, NOYAU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, NOYAU)
    n, etiq, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros_like(m)
    plus_grande = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    m = (etiq == plus_grande).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(m), contours, -1, 255, cv2.FILLED)


def forme(m):
    # rectangularité = aire du masque / aire du rectangle orienté ; allongement = grand côté / petit côté
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0
    c = max(contours, key=cv2.contourArea)
    _, (w, h), _ = cv2.minAreaRect(c)
    if min(w, h) == 0:
        return 0.0, 0.0
    return cv2.contourArea(c) / (w * h), max(w, h) / min(w, h)


def decouper(img, m):
    # rectangle orienté minimal autour du masque, puis transformation de perspective vers 256x128
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boite = cv2.boxPoints(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
    centre = boite.mean(0)
    coins = boite[np.argsort(np.arctan2(boite[:, 1] - centre[1], boite[:, 0] - centre[0]))]
    coins = np.roll(coins, -np.argmin(coins.sum(1)), axis=0).astype(np.float32)
    if np.linalg.norm(coins[3] - coins[0]) > np.linalg.norm(coins[1] - coins[0]):
        coins = np.roll(coins, -1, axis=0)      # billet vertical : grand côté à l'horizontale
    W, H = TAILLE_CROP
    cible = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    billet = cv2.warpPerspective(img, cv2.getPerspectiveTransform(coins, cible), TAILLE_CROP)
    return billet, boite


def redresser(img, m):
    # découpe le billet, sauf si le masque est trop petit ou trop grand (échec de la segmentation)
    part = m.mean() / 255
    if not 0.08 < part < 0.9:
        return None, None
    return decouper(img, m)


def recadrage_central(img, part=0.7):
    h, w = img.shape[:2]
    y0, x0 = int(h * (1 - part) / 2), int(w * (1 - part) / 2)
    c = img[y0:h - y0, x0:w - x0]
    if c.shape[0] > c.shape[1]:
        c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(c, TAILLE_CROP, interpolation=cv2.INTER_AREA)


def segmenter(img, methode='grabcut'):
    # renvoie : billet redressé, masque, boîte, échec (repli) ou non
    m = nettoyer(METHODES[methode](img))
    billet, boite = redresser(img, m)
    if billet is None:
        part = 1.0 if m.mean() / 255 >= 0.9 else 0.7
        return recadrage_central(img, part), m, None, True
    return billet, m, boite, False


def paysage(img):
    # billet vertical remis à l'horizontale (le CNN a appris sur des billets horizontaux)
    return img if img.shape[1] >= img.shape[0] else cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


def decouper_boite(img, boite, echelle=1.0, marge=0.03):
    # découpe d'une boîte (x1, y1, x2, y2) avec une petite marge ; echelle : passage à une image plus grande
    x1, y1, x2, y2 = boite
    mx, my = marge * (x2 - x1), marge * (y2 - y1)
    h, w = img.shape[:2]
    X1, Y1 = max(int((x1 - mx) * echelle), 0), max(int((y1 - my) * echelle), 0)
    X2, Y2 = min(int((x2 + mx) * echelle), w), min(int((y2 + my) * echelle), h)
    return img[Y1:Y2, X1:X2]


def plausible(m):
    # forme de billet : la zone remplit bien son rectangle orienté et est environ deux fois plus longue que large
    rect, allong = forme(m)
    return rect >= 0.85 and 1.5 <= allong <= 2.7


# ---------- descripteurs (section 3) ----------

def carac_hsv(billet):
    hsv = cv2.cvtColor(billet, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0], None, [36], [0, 180]).ravel()
    s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).ravel()
    return np.concatenate([h / h.sum(), s / s.sum()])


def carac_lab(billet):
    lab = cv2.cvtColor(billet, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.concatenate([lab.mean(0), lab.std(0)])


def carac_lbp(billet):
    gris = cv2.cvtColor(billet, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gris, P=8, R=1, method='nri_uniform')   # valeurs de 0 à 58
    h, _ = np.histogram(lbp, bins=59, range=(0, 59))
    return h / h.sum()


def carac_hog(billet):
    gris = cv2.cvtColor(cv2.resize(billet, (128, 64)), cv2.COLOR_BGR2GRAY)
    return hog(gris, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2')


GROUPES = {'hsv': carac_hsv, 'lab': carac_lab, 'lbp': carac_lbp, 'hog': carac_hog}
GROUPES_ML = ['hsv', 'lab', 'lbp']      # combinaison retenue en section 4 : couleur (HSV + Lab) + LBP


def vecteur_ml(billet):
    return np.hstack([GROUPES[g](billet) for g in GROUPES_ML])
