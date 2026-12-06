"""Entraîne YOLOv8n à trouver les billets sur les images préparées par preparer_yolo.py.

YOLO cherche une seule classe, « billet » : il localise chaque billet (une boîte par billet).
La valeur de chaque billet trouvé est ensuite donnée par ResNet18, le meilleur classifieur
du projet (99,3 % sur le test).

On part de YOLOv8n pré-entraîné sur COCO (transfer learning, comme pour les CNN de la section 5).
Images en 320 px pour rester rapide sur CPU.

Lancement : python entrainer_yolo.py     (environ 30 min sur CPU, 15 époques) -> modeles/yolo_billets.pt
"""
import os
import shutil
import time

from ultralytics import YOLO, settings

try:
    import truststore
    truststore.inject_into_ssl()             # certificats Windows (sinon erreur SSL au téléchargement)
except ImportError:
    pass

if __name__ == '__main__':
    settings.update({'sync': False})        # pas d'envoi de statistiques d'usage
    t0 = time.time()
    modele = YOLO(os.path.join('modeles', 'yolov8n.pt'))
    modele.train(data=os.path.join('donnees_yolo', 'billets.yaml'), imgsz=320, epochs=15, batch=16,
                 device='cpu', workers=2, seed=0, deterministic=True, patience=10,
                 fliplr=0.5, flipud=0.5, close_mosaic=5,
                 project=os.path.abspath('runs'), name='billets', exist_ok=True)
    shutil.copy(os.path.join(modele.trainer.save_dir, 'weights', 'best.pt'), os.path.join('modeles', 'yolo_billets.pt'))
    print(f'entraînement terminé en {(time.time() - t0) / 60:.0f} min -> modeles/yolo_billets.pt')
