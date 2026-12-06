# Reconnaissance des billets tunisiens (5, 10, 20 et 50 DT)

Projet de vision par ordinateur : méthodes classiques, apprentissage automatique (SVM),
apprentissage profond (ResNet18) et détection de plusieurs billets (YOLOv8n).

## Lancer l'application (sans aucun entraînement)

Les modèles déjà entraînés sont dans le dossier `modeles/` : l'application les utilise directement.

1. Installer Python 3.11 ou plus récent.
2. Dans le dossier du projet :

   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```

3. L'application s'ouvre dans le navigateur (http://localhost:8501).
   - **Photo** : joindre une photo ou la prendre avec la caméra du PC.
   - **Mode** : « Un billet » (toute la démarche étape par étape) ou « Plusieurs billets » (détection, valeur de chaque billet, total).

## Contenu

| Fichier | Rôle |
|---|---|
| `Projet_CV.ipynb` | notebook du projet, déjà exécuté (résultats et figures visibles sans le relancer) |
| `app.py` | application de démonstration |
| `outils_billets.py` | fonctions communes au notebook, à l'application et aux scripts |
| `modeles/` | modèles entraînés : `resnet18.pt`, `svm_couleur_lbp.joblib`, `yolo_billets.pt`, `resnet18_billets.pt` |
| `preparer_yolo.py`, `entrainer_yolo.py`, `affiner_resnet_billets.py` | fabrication des images et entraînements de la section 10 (inutiles si `modeles/` est présent) |
| `annoter.py`, `annotations/` | masques de référence pour évaluer la segmentation |

Le notebook télécharge le dataset tout seul (Kaggle, `majdihbibi/tunisian-banknotes`).
Si les modèles de `modeles/` sont présents, il ne refait pas les entraînements de la section 10.
