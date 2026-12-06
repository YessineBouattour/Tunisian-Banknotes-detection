"""Application de démonstration : reconnaissance des billets tunisiens (5, 10, 20 et 50 DT).

La photo est jointe ou prise avec la caméra du PC. L'application montre la démarche
du projet étape par étape :
- un billet : prétraitement, segmentation (K-means, Otsu, GrabCut), redressement, descripteurs
  (HSV, Lab, LBP, HOG), SVM, ResNet18 avec Grad-CAM, puis décision ;
- plusieurs billets : détection des billets par YOLOv8n, découpe, ResNet18 sur chaque billet, total.

Lancement, dans le dossier du projet :
    streamlit run app.py
Modèles utilisés (dossier modeles/) : resnet18.pt et svm_couleur_lbp.joblib (notebook, section 9.2),
yolo_billets.pt et resnet18_billets.pt (section 10.3 : entrainer_yolo.py, affiner_resnet_billets.py).
"""
import io
import os

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from matplotlib.colors import hsv_to_rgb
from PIL import Image, ImageOps
from skimage.feature import hog, local_binary_pattern
from torchvision import models, transforms as T

from outils_billets import (METHODES, NOYAU, NOMS, TAILLE_MAX, VALEURS, decouper, decouper_boite, forme,
                            masque_grabcut, nettoyer, paysage, recadrage_central, redresser, vecteur_ml)

BLEU, GRIS, TEXTE, TEXTE_2 = '#257de0', '#c8c8c8', '#191919', '#666666'
PRETRAITEMENT = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                           T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
DOSSIER = 'modeles'


# ---------- modèles ----------

@st.cache_resource
def charger_resnet(fichier='resnet18.pt'):
    # resnet18.pt : modèle de la section 5 (un billet qui remplit la photo)
    # resnet18_billets.pt : le même, affiné sur des billets découpés (affiner_resnet_billets.py)
    if not os.path.exists(os.path.join(DOSSIER, fichier)):
        fichier = 'resnet18.pt'
    modele = models.resnet18()
    modele.fc = nn.Linear(modele.fc.in_features, len(NOMS))
    modele.load_state_dict(torch.load(os.path.join(DOSSIER, fichier), map_location='cpu'))
    return modele.eval()


@st.cache_resource
def charger_svm():
    chemin = os.path.join(DOSSIER, 'svm_couleur_lbp.joblib')
    return joblib.load(chemin) if os.path.exists(chemin) else None


@st.cache_resource
def charger_yolo():
    chemin = os.path.join(DOSSIER, 'yolo_billets.pt')
    if not os.path.exists(chemin):
        return None
    from ultralytics import YOLO
    return YOLO(chemin)


# ---------- traitements ----------

def lire_photo(octets, taille_max):
    # orientation de l'appareil photo (EXIF) respectée, côté le plus long limité à taille_max
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(octets))).convert('RGB')
    img.thumbnail((taille_max, taille_max))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def a_512(img):
    # même taille que les images du dataset dans le notebook : côté le plus long = 512 px
    h, w = img.shape[:2]
    s = TAILLE_MAX / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def probas(img, fichier='resnet18.pt'):
    x = PRETRAITEMENT(Image.fromarray(rgb(img))).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(charger_resnet(fichier)(x), 1)[0].numpy()


def grad_cam(img, classe, fichier='resnet18.pt'):
    # zones de l'image qui ont le plus compté pour la classe choisie (dernier bloc de ResNet18)
    modele, sauve = charger_resnet(fichier), {}

    def accroche(module, entree, sortie):
        sauve['activ'] = sortie
        sortie.register_hook(lambda g: sauve.update(grad=g))

    h = modele.layer4.register_forward_hook(accroche)
    try:
        with torch.enable_grad():
            x = PRETRAITEMENT(Image.fromarray(rgb(img))).unsqueeze(0).requires_grad_(True)
            sortie = modele(x)
            modele.zero_grad()
            sortie[0, classe].backward()
    finally:
        h.remove()
    poids = sauve['grad'].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((poids * sauve['activ']).sum(1))[0].detach().numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), (img.shape[1], img.shape[0]))
    chaleur = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.55, chaleur, 0.45, 0)


@st.cache_data(show_spinner=False, max_entries=8)
def analyser_un_billet(octets):
    img = a_512(lire_photo(octets, 1600))
    masques = {nom: f(img) for nom, f in METHODES.items()}
    m = nettoyer(masques['grabcut'])
    rect, allong = forme(m)
    part = m.mean() / 255
    billet, boite = redresser(img, m)
    echec = billet is None
    if echec:
        billet = recadrage_central(img, 1.0 if part >= 0.9 else 0.7)
    gris = cv2.cvtColor(billet, cv2.COLOR_BGR2GRAY)
    _, image_hog = hog(cv2.resize(gris, (128, 64)), orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), visualize=True)
    svm = charger_svm()
    x = vecteur_ml(billet)[None]
    # ResNet18 : le billet découpé (modèle affiné sur des billets découpés) quand GrabCut l'a trouvé ;
    # sinon la photo entière (modèle de la section 5)
    entree, fichier = (img, 'resnet18.pt') if echec else (billet, 'resnet18_billets.pt')
    p = probas(entree, fichier)
    return {'img': img, 'masques': masques, 'masque': m, 'rect': rect, 'allong': allong, 'part': part,
            'billet': billet, 'boite': boite, 'echec': echec,
            'lbp': local_binary_pattern(gris, 8, 1, 'nri_uniform'), 'hog': image_hog,
            'hsv': cv2.calcHist([cv2.cvtColor(billet, cv2.COLOR_BGR2HSV)], [0], None, [36], [0, 180]).ravel(),
            'svm': None if svm is None else (int(svm.predict(x)[0]), svm.decision_function(x)[0]),
            'proba': p, 'cam': grad_cam(entree, int(p.argmax()), fichier)}


@st.cache_data(show_spinner=False, max_entries=8)
def analyser_plusieurs(octets, seuil):
    grande = lire_photo(octets, 1600)
    img = a_512(grande)
    resultat = charger_yolo().predict(img, imgsz=320, conf=seuil, iou=0.5, device='cpu', verbose=False)[0]
    trouves = []
    for boite, conf in zip(resultat.boxes.xyxy.numpy(), resultat.boxes.conf.numpy()):
        # découpe dans la photo en meilleure résolution, billet remis à l'horizontale
        crop = paysage(decouper_boite(grande, boite, grande.shape[1] / img.shape[1]))
        p = probas(crop, 'resnet18_billets.pt')
        trouves.append({'boite': boite, 'conf_yolo': float(conf), 'crop': a_512(crop), 'proba': p,
                        'classe': int(p.argmax())})
    trouves.sort(key=lambda t: (t['boite'][0], t['boite'][1]))     # de gauche à droite
    return img, trouves


@st.cache_data(show_spinner=False, max_entries=8)
def analyser_grabcut(octets, part_min=0.03):
    # méthode classique (section 10.1 du notebook) : zones GrabCut en forme de billet, puis ResNet18
    img = a_512(lire_photo(octets, 1600))
    m = cv2.morphologyEx(masque_grabcut(img), cv2.MORPH_CLOSE, NOYAU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, NOYAU)
    n, etiq, stats, _ = cv2.connectedComponentsWithStats(m)
    trouves = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < part_min * m.size:
            continue
        mk = (etiq == k).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mk = cv2.drawContours(np.zeros_like(mk), contours, -1, 255, cv2.FILLED)
        rect, allong = forme(mk)
        if rect < 0.75 or not 1.3 <= allong <= 3.0:
            continue
        billet, boite = decouper(img, mk)
        p = probas(billet)
        trouves.append({'contour': boite, 'classe': int(p.argmax()), 'proba': p})
    return img, m, trouves


# ---------- affichage ----------

def style(ax):
    for cote in ('top', 'right', 'left'):
        ax.spines[cote].set_visible(False)
    ax.spines['bottom'].set_color(GRIS)
    ax.tick_params(colors=TEXTE_2, labelsize=9, length=0)
    ax.grid(axis='x', color='#ececec', linewidth=0.8)
    ax.set_axisbelow(True)


def barres(valeurs, titre, texte_valeur, probabilites=True):
    # une barre par billet ; la classe choisie en bleu, les autres en gris
    choisi = int(np.argmax(valeurs))
    fig, ax = plt.subplots(figsize=(5, 1.8))
    ax.barh(NOMS, valeurs, color=[BLEU if i == choisi else GRIS for i in range(len(NOMS))], height=0.55)
    ax.invert_yaxis()
    ax.text(valeurs[choisi], choisi, '  ' + texte_valeur, va='center', fontsize=9, color=TEXTE)
    ax.set_title(titre, loc='left', fontsize=10, color=TEXTE)
    if probabilites:
        ax.set_xlim(0, 1)
    style(ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def histogramme_teinte(h):
    # chaque barre a la couleur de la teinte qu'elle compte
    centres = (np.arange(36) + 0.5) / 36
    couleurs = hsv_to_rgb(np.stack([centres, np.full(36, 0.75), np.full(36, 0.9)], 1))
    fig, ax = plt.subplots(figsize=(5, 1.9))
    ax.bar(centres * 360, h / h.sum(), width=8, color=couleurs)
    ax.set_xlim(0, 360)
    ax.set_xlabel('teinte (degrés)', fontsize=9, color=TEXTE_2)
    ax.set_title('Histogramme de teinte H (36 valeurs)', loc='left', fontsize=10, color=TEXTE)
    style(ax)
    ax.grid(axis='x', visible=False)
    ax.grid(axis='y', color='#ececec', linewidth=0.8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def dessiner(img, trouves, avec_valeur=True):
    vis = rgb(img).copy()
    for t in trouves:
        x1, y1, x2, y2 = t['boite'].astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (37, 125, 224), 3)
        texte = f"{NOMS[t['classe']]} {t['proba'].max():.0%}" if avec_valeur else f"billet {t['conf_yolo']:.0%}"
        (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y = max(y1, th + 8)
        cv2.rectangle(vis, (x1, y - th - 8), (x1 + tw + 8, y), (37, 125, 224), -1)
        cv2.putText(vis, texte, (x1 + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return vis


def etape(numero, titre, explication):
    st.subheader(f'{numero}. {titre}')
    st.write(explication)


def page_un_billet(octets, demarche):
    with st.spinner('Analyse en cours...'):
        r = analyser_un_billet(octets)
    p, c = r['proba'], int(r['proba'].argmax())
    st.header(f'Résultat : {NOMS[c]}  ({p.max():.0%})')
    if p.max() < 0.6:
        st.warning('Réponse peu sûre : reprenez la photo de plus près, billet bien visible.')
    if not demarche:
        st.image(rgb(r['img']), width='stretch')
        return

    img = r['img']
    etape(1, 'Prétraitement',
          "La photo est remise dans le bon sens (orientation enregistrée par l'appareil), puis son côté le "
          "plus long est ramené à 512 pixels, comme toutes les images du dataset dans le notebook.")
    st.image(rgb(img), caption=f'{img.shape[1]} x {img.shape[0]} pixels', width='stretch')

    etape(2, 'Segmentation : séparer le billet du fond',
          "Trois méthodes classiques donnent un masque (blanc = billet). K-means regroupe les pixels de "
          "couleur proche, Otsu seuille la saturation, GrabCut modélise les couleurs du billet et du fond. "
          "GrabCut est retenue : c'est la plus proche des 37 masques dessinés à la main "
          "(IoU 0,79, contre 0,46 pour K-means et 0,26 pour Otsu).")
    cols = st.columns(3)
    for col, (nom, titre) in zip(cols, [('kmeans', 'K-means'), ('otsu', 'Otsu'), ('grabcut', 'GrabCut')]):
        col.image(r['masques'][nom], caption=titre, width='stretch')
    st.write("Le masque GrabCut est nettoyé (fermeture, ouverture, plus grande zone), puis sa forme est "
             "contrôlée : un billet est un rectangle environ deux fois plus long que large.")
    vis = rgb(img).copy()
    contours, _ = cv2.findContours(r['masque'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (255, 200, 0), 2)
    if r['boite'] is not None:
        cv2.drawContours(vis, [r['boite'].astype(int)], -1, (37, 125, 224), 3)
    cols = st.columns(2)
    cols[0].image(r['masque'], caption='masque GrabCut nettoyé', width='stretch')
    cols[1].image(vis, caption='contour (jaune) et rectangle orienté (bleu)', width='stretch')
    st.write(f"Rectangularité : **{r['rect']:.2f}** (1 = rectangle parfait) — allongement : "
             f"**{r['allong']:.2f}** (≈ 2 attendu) — part de l'image : **{r['part']:.0%}**")
    if r['echec']:
        st.info("Masque de taille non plausible : on garde l'image entière (ou sa partie centrale) "
                "au lieu du billet découpé.")

    etape(3, 'Redressement',
          "Le rectangle orienté est transformé en une image droite de 256 x 128 pixels : le billet a "
          "toujours la même taille et la même orientation, quelle que soit sa position sur la photo.")
    st.image(rgb(r['billet']), width=320)

    etape(4, 'Descripteurs',
          "Le billet devient un vecteur de 117 nombres : la couleur (histogrammes de teinte et de "
          "saturation HSV : 52 valeurs ; moyenne et écart-type Lab : 6) et la texture (histogramme LBP : "
          "59 valeurs). Le HOG, qui décrit la forme des contours, est affiché mais pas utilisé : il "
          "faisait baisser les résultats (section 4).")
    histogramme_teinte(r['hsv'])
    lbp = (255 * r['lbp'] / 58).astype(np.uint8)
    hog_img = (255 * r['hog'] / (r['hog'].max() + 1e-8)).astype(np.uint8)
    cols = st.columns(2)
    cols[0].image(lbp, caption='image LBP (texture locale)', width='stretch')
    cols[1].image(cv2.resize(hog_img, (256, 128)), caption='HOG (orientation des contours)', width='stretch')

    etape(5, 'Méthode ML : SVM',
          "Le vecteur de 117 nombres est normalisé puis classé par un SVM à noyau RBF (C = 10, "
          "gamma = 0,01, choisis par validation croisée). Précision sur le test : 94,0 %.")
    if r['svm'] is None:
        st.info('Modèle SVM absent (modeles/svm_couleur_lbp.joblib) : étape non disponible.')
    else:
        c_svm, scores = r['svm']
        barres(scores, f'SVM : {NOMS[c_svm]}  (score de décision, le plus haut gagne)', f'{scores[c_svm]:.2f}',
               probabilites=False)

    if r['echec']:
        explication = ("Le billet n'a pas été découpé : le réseau reçoit la photo entière en 224 x 224 "
                       "(modèle de la section 5, entraîné sur des photos où le billet remplit l'image).")
    else:
        explication = ("Le réseau reçoit le billet découpé à l'étape 3, en 224 x 224 (modèle affiné sur des "
                       "billets découpés, section 10.3). Un billet petit ou vertical sur la photo est ainsi "
                       "vu comme pendant l'entraînement.")
    etape(6, 'Méthode DL : ResNet18',
          explication + " Grad-CAM colore en rouge les zones qui ont le plus compté dans sa décision. "
          "Précision sur les 134 images du test : 99,3 %.")
    barres(p, f'ResNet18 : {NOMS[c]}  (probabilités)', f'{p.max():.0%}')
    st.image(rgb(r['cam']), caption='Grad-CAM', width='stretch' if r['echec'] else 512)

    etape(7, 'Décision',
          "Le résultat affiché est celui de ResNet18, le système le plus précis et le plus robuste du projet.")
    if r['svm'] is not None:
        if r['svm'][0] == c:
            st.success(f'Les deux méthodes sont d\'accord : {NOMS[c]}.')
        else:
            st.warning(f"Les deux méthodes ne sont pas d'accord : SVM {NOMS[r['svm'][0]]}, "
                       f"ResNet18 {NOMS[c]}. On garde ResNet18.")


def page_plusieurs(octets, demarche):
    if charger_yolo() is None:
        st.error('Modèle YOLO absent (modeles/yolo_billets.pt) : lancer python entrainer_yolo.py.')
        return
    seuil = st.slider('Seuil de confiance de YOLO', 0.1, 0.95, 0.75, 0.05,
                      help='Une boîte est gardée si YOLO est au moins aussi sûr que ce seuil.')
    with st.spinner('Recherche des billets...'):
        img, trouves = analyser_plusieurs(octets, seuil)
    total = sum(VALEURS[t['classe']] for t in trouves)
    st.header(f'{len(trouves)} billet(s) : total {total} DT')
    st.image(dessiner(img, trouves), width='stretch')
    doutes = [i + 1 for i, t in enumerate(trouves) if t['proba'].max() < 0.6]
    if doutes:
        st.warning(f"Valeur peu sûre pour le(s) billet(s) n° {', '.join(map(str, doutes))} (de gauche à droite) : "
                   "souvent un billet caché en partie par un autre. Séparez les billets et reprenez la photo.")
    if not demarche:
        return

    etape(1, 'Prétraitement',
          "Photo remise dans le bon sens, côté le plus long ramené à 512 pixels.")
    st.image(rgb(img), width='stretch')

    etape(2, 'Détection des billets : YOLOv8n',
          "YOLO parcourt l'image une seule fois et propose une boîte par billet avec un score de confiance. "
          "Il a été entraîné à trouver des « billets », sans regarder leur valeur, sur 600 images fabriquées "
          "à partir du dataset : billets collés sur des fonds variés, séparés ou superposés.")
    st.image(dessiner(img, trouves, avec_valeur=False), width='stretch')
    if not trouves:
        st.info('Aucun billet trouvé : baissez le seuil de confiance ou reprenez la photo.')
        return

    etape(3, 'Découpe et classification : ResNet18 sur chaque billet',
          "Chaque boîte est découpée dans la photo (billet remis à l'horizontale), puis donnée à ResNet18, "
          "qui donne la valeur du billet. C'est le ResNet18 de la section 5, affiné sur des billets découpés "
          "(petits, obliques, parfois en partie cachés) pour ce mode.")
    for debut in range(0, len(trouves), 3):
        cols = st.columns(3)
        for col, t in zip(cols, trouves[debut:debut + 3]):
            with col:
                st.image(rgb(t['crop']), caption=f"{NOMS[t['classe']]} ({t['proba'].max():.0%})", width='stretch')
                barres(t['proba'], NOMS[t['classe']], f"{t['proba'].max():.0%}")

    etape(4, 'Total', "Somme des valeurs des billets trouvés.")
    st.dataframe(pd.DataFrame({
        'billet': [f'n° {i + 1}' for i in range(len(trouves))],
        'valeur': [NOMS[t['classe']] for t in trouves],
        'confiance YOLO (billet)': [f"{t['conf_yolo']:.0%}" for t in trouves],
        'confiance ResNet18 (valeur)': [f"{t['proba'].max():.0%}" for t in trouves]}), hide_index=True)
    st.write(f'**Total : {total} DT**')

    with st.expander('Comparaison : recherche des billets par la méthode classique (GrabCut)'):
        st.write("Avant YOLO, les billets étaient cherchés avec GrabCut : on garde les zones du masque qui ont "
                 "une forme de billet. Cela marche sur un fond uni avec des billets bien séparés, mais échoue "
                 "dès que le fond est texturé ou que les billets se touchent.")
        img_g, m, trouves_g = analyser_grabcut(octets)
        vis = rgb(img_g).copy()
        for t in trouves_g:
            cv2.drawContours(vis, [t['contour'].astype(int)], -1, (37, 125, 224), 3)
        cols = st.columns(2)
        cols[0].image(m, caption='masque GrabCut', width='stretch')
        cols[1].image(vis, caption=f'{len(trouves_g)} zone(s) en forme de billet', width='stretch')
        if trouves_g:
            st.write('Valeurs : ' + ', '.join(NOMS[t['classe']] for t in trouves_g)
                     + f" — total {sum(VALEURS[t['classe']] for t in trouves_g)} DT")


# ---------- page ----------

st.set_page_config(page_title='Billets tunisiens', layout='centered')
st.title('Reconnaissance des billets tunisiens')
st.write('Billets de 5, 10, 20 et 50 DT. Projet de vision par ordinateur : méthode classique, '
         'apprentissage automatique (SVM) et apprentissage profond (ResNet18, YOLO).')

col1, col2 = st.columns(2)
source = col1.radio('Photo', ['Joindre une photo', 'Prendre une photo'])
mode = col2.radio('Mode', ['Un billet', 'Plusieurs billets'])
if source == 'Joindre une photo':
    fichier = st.file_uploader('Choisir une photo', type=['jpg', 'jpeg', 'png'])
else:
    fichier = st.camera_input('Prendre une photo')
demarche = st.toggle('Afficher la démarche étape par étape', value=True)

if fichier is not None:
    if mode == 'Un billet':
        page_un_billet(fichier.getvalue(), demarche)
    else:
        page_plusieurs(fichier.getvalue(), demarche)
