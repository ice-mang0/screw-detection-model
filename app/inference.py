"""ONNX Runtime inference for the screw detector. No PyTorch needed.

Works with a one-class model (screw) or a multi-class model (for example
screw + pile). Class names are read from the model file.

Pipeline for one image:
  1. preprocess : letterbox to the model size, BGR->RGB, scale to 0..1, channels first
  2. run        : ONNX Runtime on the CPU
  3. postprocess: best class per candidate, confidence filter, per-class NMS, undo letterbox
"""
import ast
import time

import cv2
import numpy as np
import onnxruntime as ort


class ScrewDetector:
    def __init__(self, model_path, conf=0.25, iou=0.45, threads=2):
        self.conf = conf
        self.iou = iou
        opts = ort.SessionOptions()
        # Docker --cpus=2 limits CPU time but the process still sees every host core,
        # so the thread count must be set explicitly or the model gets throttled.
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.size = (h if isinstance(h, int) else 640, w if isinstance(w, int) else 640)
        self.names = self._read_names()

    def _read_names(self):
        """Class names stored in the ONNX file by the Ultralytics export."""
        try:
            raw = self.session.get_modelmeta().custom_metadata_map.get("names")
            names = ast.literal_eval(raw) if raw else None
            if isinstance(names, dict) and names:
                return {int(k): str(v) for k, v in names.items()}
        except Exception:
            pass
        return {0: "screw"}

    # ------------------------------------------------------------------ preprocess
    def _preprocess(self, img):
        h, w = img.shape[:2]
        th, tw = self.size
        scale = min(tw / w, th / h)
        nw, nh = round(w * scale), round(h * scale)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)   # gray padding, as in training
        pad_x, pad_y = (tw - nw) // 2, (th - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        blob = blob[None] / 255.0
        return blob, scale, pad_x, pad_y

    # ----------------------------------------------------------------- postprocess
    def _postprocess(self, out, scale, pad_x, pad_y, img_w, img_h):
        pred = np.squeeze(out, 0)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T                       # (4+nc, N) -> (N, 4+nc)
        nc = len(self.names)

        if pred.shape[0] <= 300 and pred.shape[1] == 6:
            # End-to-end export: x1, y1, x2, y2, score, class. NMS is already done.
            pred = pred[pred[:, 4] >= self.conf]
            if len(pred) == 0:
                return []
            x1, y1, x2, y2 = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            scores, cls_ids = pred[:, 4], pred[:, 5].astype(int)
        elif pred.shape[1] == 4 + nc:
            # Standard export: cx, cy, w, h, then one score per class. Needs NMS.
            class_scores = pred[:, 4:]
            cls_ids = class_scores.argmax(axis=1)
            scores = class_scores.max(axis=1)
            mask = scores >= self.conf
            pred, scores, cls_ids = pred[mask], scores[mask], cls_ids[mask]
            if len(pred) == 0:
                return []
            cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
            keep = []
            for c in np.unique(cls_ids):                       # NMS inside each class
                idx = np.where(cls_ids == c)[0]
                k = cv2.dnn.NMSBoxes(xywh[idx].tolist(), scores[idx].tolist(), self.conf, self.iou)
                keep.extend(idx[np.array(k).reshape(-1).astype(int)].tolist())
            if not keep:
                return []
            keep = np.array(keep)
            xywh, scores, cls_ids = xywh[keep], scores[keep], cls_ids[keep]
            x1, y1 = xywh[:, 0], xywh[:, 1]
            x2, y2 = x1 + xywh[:, 2], y1 + xywh[:, 3]
        else:
            raise ValueError(
                f"Unexpected model output shape {out.shape} for {nc} class(es). Open the "
                ".onnx in Netron and adjust _postprocess() to match."
            )

        # undo the letterbox: remove padding, divide by scale, clip to the image
        x1 = np.clip((x1 - pad_x) / scale, 0, img_w)
        x2 = np.clip((x2 - pad_x) / scale, 0, img_w)
        y1 = np.clip((y1 - pad_y) / scale, 0, img_h)
        y2 = np.clip((y2 - pad_y) / scale, 0, img_h)

        dets = [
            {
                "x1": float(a), "y1": float(b), "x2": float(c), "y2": float(d),
                "conf": float(s), "cls": self.names.get(int(k), str(int(k))),
            }
            for a, b, c, d, s, k in zip(x1, y1, x2, y2, scores, cls_ids)
        ]
        dets.sort(key=lambda d: d["conf"], reverse=True)
        return dets

    # ---------------------------------------------------------------------- public
    def detect(self, img_bgr):
        """Return (detections, timing). Boxes are in the original image's pixels."""
        h, w = img_bgr.shape[:2]
        t0 = time.perf_counter()
        blob, scale, pad_x, pad_y = self._preprocess(img_bgr)
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input_name: blob})[0]
        t2 = time.perf_counter()
        dets = self._postprocess(out, scale, pad_x, pad_y, w, h)
        t3 = time.perf_counter()
        timing = {
            "preprocess_ms": (t1 - t0) * 1000,
            "model_ms": (t2 - t1) * 1000,
            "postprocess_ms": (t3 - t2) * 1000,
        }
        return dets, timing
