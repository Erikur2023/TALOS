"""Camera tete du G1 (RGB + profondeur, mujoco.Renderer) et detecteur YOLOX (ONNX officiel, onnxruntime).

YOLOX : Megvii-BaseDetection/YOLOX, Apache-2.0. Pre et post-traitement repris de YOLOX/yolox/data/data_augment.py
(preproc : letterbox 114, BGR, pas de normalisation) et YOLOX/yolox/utils/demo_utils.py (demo_postprocess : grilles
strides 8/16/32) ; credit dans talos2/README.md. Poids : release officielle 0.1.1rc0, verifies par fetch.verify_weights.

Position d'une detection : profondeur rendue (camera RGB-D, ~ RealSense D435 de la tete du G1) au 25e centile dans le
centre de la boite, retroprojetee par le modele de stenope, puis passee dans le repere monde avec la pose de la camera.
ASSUMPTION : la pose de la camera est la pose vraie (en reel : SLAM LiDAR du G1) ; la profondeur n'est pas bruitee."""
import cv2
import mujoco
import numpy as np

from .building import CAM_FOVY, CAM_H, CAM_W, G_CEIL
from .fetch import fetch_weights

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"]


class YoloX:
    def __init__(self, name="yolox_s", score_thr=0.35, nms_thr=0.45, input_size=640, threads=4):
        import onnxruntime as ort
        path = fetch_weights(name)               # telecharge si absent + verifie taille, graphe et SHA-256
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = input_size
        self.score_thr, self.nms_thr = score_thr, nms_thr
        grids, strides = [], []
        for s in (8, 16, 32):
            n = input_size // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grid = np.concatenate(grids, 0).astype(np.float32)
        self.stride = np.concatenate(strides, 0).astype(np.float32)

    def __call__(self, rgb):
        """rgb : HxWx3 uint8. Retourne liste de (x0, y0, x1, y1, score, classe)."""
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:int(h * r), :int(w * r)] = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        x = np.ascontiguousarray(pad.transpose(2, 0, 1)[None], np.float32)
        out = self.sess.run(None, {self.inp: x})[0][0]
        xy = (out[:, :2] + self.grid) * self.stride
        wh = np.exp(out[:, 2:4]) * self.stride
        scores = out[:, 4:5] * out[:, 5:]
        cls = scores.argmax(1)
        sc = scores[np.arange(len(cls)), cls]
        keep = sc > self.score_thr
        if not keep.any():
            return []
        xy, wh, sc, cls = xy[keep] / r, wh[keep] / r, sc[keep], cls[keep]
        boxes = np.c_[xy - wh / 2, xy + wh / 2]
        dets = []
        for c in np.unique(cls):                           # NMS par classe (comme multiclass_nms de YOLOX)
            idx = np.flatnonzero(cls == c)
            b = boxes[idx]
            k = cv2.dnn.NMSBoxes(np.c_[b[:, :2], b[:, 2:] - b[:, :2]].tolist(), sc[idx].tolist(), self.score_thr, self.nms_thr)
            for j in np.array(k).ravel():
                i = idx[j]
                x0, y0, x1, y1 = np.clip(boxes[i], [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1])
                dets.append((float(x0), float(y0), float(x1), float(y1), float(sc[i]), COCO[int(c)]))
        return dets


class HeadCamera:
    """Rendu RGB + profondeur de la camera 'recon_cam' (plafond visible)."""
    def __init__(self, m, w=CAM_W, h=CAM_H, cam="recon_cam"):
        self.m, self.w, self.h = m, w, h
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        self.rgb_r = mujoco.Renderer(m, h, w)
        self.dep_r = mujoco.Renderer(m, h, w)
        self.dep_r.enable_depth_rendering()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[G_CEIL] = 1
        self.f = (h / 2) / np.tan(np.deg2rad(CAM_FOVY) / 2)

    def grab(self, d):
        self.rgb_r.update_scene(d, self.cam_id, scene_option=self.opt)
        self.dep_r.update_scene(d, self.cam_id, scene_option=self.opt)
        return self.rgb_r.render().copy(), self.dep_r.render().copy()

    def locate(self, d, depth, box):
        """Position monde (x, y, z) et profondeur de l'objet dans la boite, ou None."""
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = max(2, (x1 - x0) / 4), max(2, (y1 - y0) / 4)
        patch = depth[int(cy - hh):int(cy + hh) + 1, int(cx - hw):int(cx + hw) + 1]
        patch = patch[np.isfinite(patch) & (patch > 0.05)]
        if patch.size == 0:
            return None
        z = float(np.percentile(patch, 25))
        pc = np.array([(cx - self.w / 2) / self.f * z, -(cy - self.h / 2) / self.f * z, -z])
        R = d.cam_xmat[self.cam_id].reshape(3, 3)
        return d.cam_xpos[self.cam_id] + R @ pc, z


def draw(rgb, dets, text=None):
    img = rgb.copy()
    for (x0, y0, x1, y1, s, c, *rest) in dets:
        col = (255, 60, 40) if not rest or rest[0] is None else (40, 220, 90)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), col, 2)
        lab = f"{c} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (int(x0), int(y0) - th - 6), (int(x0) + tw + 4, int(y0)), col, -1)
        cv2.putText(img, lab, (int(x0) + 2, int(y0) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if text:
        cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img
