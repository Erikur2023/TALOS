"""Point d'entrée de ``train.py`` / ``tools/deployment/export_onnx.py`` de D-FINE (lancé par train_dfine.py).

D-FINE appelle directement ``torchvision.datasets.CocoDetection.__init__`` (il saute celui de faster-coco-eval) : si
le vrai ``pycocotools`` est installé, l'évaluateur faster-coco-eval reçoit un objet COCO incompatible et la validation
plante (« 'COCO' object has no attribute 'getAnns' »). On fait passer faster-coco-eval pour pycocotools avant tout
import, dans le processus principal comme dans les processus du DataLoader (Windows : spawn ré-importe ce fichier).

    python _dfine_entry.py <script D-FINE> [arguments...]      (cwd = dossier D-FINE)
"""
import runpy
import sys

import faster_coco_eval

faster_coco_eval.init_as_pycocotools()

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, ".")
    runpy.run_path(script, run_name="__main__")
