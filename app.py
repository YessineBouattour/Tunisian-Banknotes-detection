"""Application de démonstration : reconnaissance des billets tunisiens depuis un téléphone.

Lancement (sur le PC, dans le dossier du projet) :
    streamlit run app.py --server.address 0.0.0.0
Puis, sur un téléphone connecté au même Wi-Fi, ouvrir l'adresse http://<adresse IP du PC>:8501
(l'adresse IP s'obtient avec la commande ipconfig).

Le modèle utilisé est ResNet18, entraîné dans le notebook (poids enregistrés dans modeles/resnet18.pt).
"""
import os

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms as T

CLASSES = ['5 DT', '10 DT', '20 DT', '50 DT']
VALEURS = [5, 10, 20, 50]
TAILLE_MAX = 512
TAILLE_CROP = (256, 128)
NOYAU = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
PRETRAITEMENT = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                           T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


@st.cache_resource
def charger_modele():
    modele = models.resnet18()
    modele.fc = nn.Linear(modele.fc.in_features, len(CLASSES))
    modele.load_state_dict(torch.load(os.path.join('modeles', 'resnet18.pt'), map_location='cpu'))
    return modele.eval()


def lire_photo(fichier):
    # orientation du téléphone (EXIF) respectée, puis côté le plus long ramené à 512 px
    img = ImageOps.exif_transpose(Image.open(fichier)).convert('RGB')
    img.thumbnail((TAILLE_MAX, TAILLE_MAX))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def probas(img):
    x = PRETRAITEMENT(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(charger_modele()(x), 1)[0].numpy()


def masque_grabcut(img, marge=0.02):
    petit = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = petit.shape[:2]
    rect = (int(w * marge), int(h * marge), int(w * (1 - 2 * marge)), int(h * (1 - 2 * marge)))
    m = np.zeros((h, w), np.uint8)
    cv2.setRNGSeed(0)
    cv2.grabCut(petit, m, rect, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
    m = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


def decouper(img, contour):
    # rectangle orienté autour du billet, puis billet redressé en 256x128
    boite = cv2.boxPoints(cv2.minAreaRect(contour))
    centre = boite.mean(0)
    coins = boite[np.argsort(np.arctan2(boite[:, 1] - centre[1], boite[:, 0] - centre[0]))]
    coins = np.roll(coins, -np.argmin(coins.sum(1)), axis=0).astype(np.float32)
    if np.linalg.norm(coins[3] - coins[0]) > np.linalg.norm(coins[1] - coins[0]):
        coins = np.roll(coins, -1, axis=0)
    W, H = TAILLE_CROP
    cible = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(coins, cible), TAILLE_CROP), boite


def trouver_billets(img, part_min=0.03):
    # même méthode que la section 9.2 du notebook
    m = cv2.morphologyEx(masque_grabcut(img), cv2.MORPH_CLOSE, NOYAU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, NOYAU)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    trouves = []
    for c in contours:
        aire = cv2.contourArea(c)
        _, (w, h), _ = cv2.minAreaRect(c)
        if aire < part_min * m.size or min(w, h) == 0:
            continue
        if aire / (w * h) < 0.75 or not 1.3 <= max(w, h) / min(w, h) <= 3.0:
            continue
        billet, boite = decouper(img, c)
        p = probas(billet)
        trouves.append((boite, int(p.argmax()), float(p.max())))
    if not trouves:
        p = probas(img)
        trouves.append((None, int(p.argmax()), float(p.max())))
    return trouves


st.set_page_config(page_title='Billets tunisiens', layout='centered')
st.title('Reconnaissance des billets tunisiens')
st.write('Prenez en photo un billet de 5, 10, 20 ou 50 DT.')

mode = st.radio('Mode', ['Un billet', 'Plusieurs billets (séparés)'], horizontal=True)
fichier = st.file_uploader('Photo', type=['jpg', 'jpeg', 'png'])

if fichier is not None:
    img = lire_photo(fichier)
    if mode == 'Un billet':
        p = probas(img)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.header(f'{CLASSES[p.argmax()]}  ({p.max():.0%})')
        if p.max() < 0.6:
            st.warning('Réponse peu sûre : reprenez la photo de plus près, billet bien visible.')
        st.bar_chart({'probabilité': {c: float(v) for c, v in zip(CLASSES, p)}}, horizontal=True)
    else:
        with st.spinner('Recherche des billets...'):
            trouves = trouver_billets(img)
        vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for boite, classe, conf in trouves:
            if boite is not None:
                b = boite.astype(int)
                cv2.drawContours(vis, [b], -1, (0, 255, 0), 3)
                cv2.putText(vis, CLASSES[classe], (int(b[:, 0].min()), max(int(b[:, 1].min()) - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        st.image(vis, use_container_width=True)
        st.header(f'{len(trouves)} billet(s) : total {sum(VALEURS[c] for _, c, _ in trouves)} DT')
        for _, classe, conf in trouves:
            st.write(f'- {CLASSES[classe]} (confiance {conf:.0%})')
