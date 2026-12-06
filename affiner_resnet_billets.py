"""Affine ResNet18 pour classer les billets découpés par YOLO (mode « plusieurs billets »).

Le ResNet18 de la section 5 a appris sur des photos où le billet remplit l'image. Sur un billet
découpé dans une photo à plusieurs billets (petit, oblique, en partie caché par un autre), il se
trompe plus souvent. On repart donc de ses poids et on l'entraîne quelques époques de plus sur :
- les billets découpés dans les images fabriquées par preparer_yolo.py (boîtes connues) ;
- les images d'origine du train, pour qu'il reste bon sur un billet seul.
Seul le dernier bloc et la couche de sortie sont entraînés, avec la même augmentation qu'en
section 5. Aucune image du test n'est utilisée.

Lancement : python affiner_resnet_billets.py    (environ 10 min sur CPU) -> modeles/resnet18_billets.pt
"""
import copy
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

from outils_billets import GRAINE, charger_image, decouper_boite, lister_images, paysage, racine_dataset

EPOQUES = 5
MOYENNE, ECART = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
aug_train = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    T.ToTensor(), T.Normalize(MOYENNE, ECART)])
aug_eval = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MOYENNE, ECART)])


class Billets(Dataset):
    def __init__(self, images, etiquettes, transfo):
        self.images, self.y, self.transfo = images, etiquettes, transfo

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.transfo(Image.fromarray(cv2.cvtColor(self.images[i], cv2.COLOR_BGR2RGB))), self.y[i]


def crops(split):
    # billets découpés dans les images fabriquées, comme dans l'application (marge 3 %, remis à l'horizontale)
    verite = json.load(open(os.path.join('donnees_yolo', f'boites_{split}.json'), encoding='utf-8'))
    images, y = [], []
    for nom, v in verite.items():
        img = cv2.imread(os.path.join('donnees_yolo', 'images', split, nom + '.jpg'))
        for c, x, yb, w, h in v['boites']:
            images.append(paysage(decouper_boite(img, (x, yb, x + w, yb + h))))
            y.append(c)
    return images, y


def precision(modele, dl):
    modele.eval()
    bons = 0
    with torch.no_grad():
        for x, y in dl:
            bons += (modele(x).argmax(1) == y).sum().item()
    return bons / len(dl.dataset)


if __name__ == '__main__':
    torch.manual_seed(GRAINE)
    torch.set_num_threads(os.cpu_count())
    t0 = time.time()

    # images d'origine du train : même séparation 85 / 15 % que la section 5
    infos = [x for x in lister_images(racine_dataset()) if x['split'] == 'train']
    X = [charger_image(x['chemin']) for x in infos]
    y = np.array([x['classe'] for x in infos])
    i_tr, i_val = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=GRAINE)
    c_tr, y_ctr = crops('train')
    c_val, y_cval = crops('val')
    dl_train = DataLoader(Billets([X[i] for i in i_tr] + c_tr, list(y[i_tr]) + y_ctr, aug_train),
                          batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(GRAINE))
    dl_val = DataLoader(Billets([X[i] for i in i_val] + c_val, list(y[i_val]) + y_cval, aug_eval), batch_size=64)
    print(f'entraînement : {len(i_tr)} images + {len(c_tr)} billets découpés ; '
          f'validation : {len(i_val)} images + {len(c_val)} billets découpés')

    modele = models.resnet18()
    modele.fc = nn.Linear(modele.fc.in_features, 4)
    modele.load_state_dict(torch.load(os.path.join('modeles', 'resnet18.pt'), map_location='cpu'))
    for p in modele.parameters():
        p.requires_grad = False
    for p in list(modele.layer4.parameters()) + list(modele.fc.parameters()):
        p.requires_grad = True
    optim = torch.optim.AdamW([p for p in modele.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    critere = nn.CrossEntropyLoss()

    meilleure, meilleurs_poids = precision(modele, dl_val), copy.deepcopy(modele.state_dict())
    print(f'avant affinage : précision validation {meilleure:.3f}')
    for e in range(EPOQUES):
        modele.train()
        for xb, yb in dl_train:
            optim.zero_grad()
            critere(modele(xb), yb).backward()
            optim.step()
        acc = precision(modele, dl_val)
        print(f'époque {e + 1} : précision validation {acc:.3f}  [{time.time() - t0:.0f} s]')
        if acc >= meilleure:
            meilleure, meilleurs_poids = acc, copy.deepcopy(modele.state_dict())
    torch.save(meilleurs_poids, os.path.join('modeles', 'resnet18_billets.pt'))
    print(f'terminé en {(time.time() - t0) / 60:.0f} min -> modeles/resnet18_billets.pt')
