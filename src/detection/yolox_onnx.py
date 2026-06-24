"""YOLOX ONNX 검출기.

추론/테스트 시 전체 프레임에서 객체를 검출해 bbox 를 크롭하기 위한 모듈.
전처리(레터박스 114 패딩)와 후처리(center->corner, conf 필터, NMS)는
deego-jetson/utils.py 의 preproc()/postprocess() 의미를 그대로 따르되,
가중치가 ONNX 이므로 onnxruntime 으로 재구성하고 grid/stride 디코딩을 추가했다.
검출 목적은 '위치 파악'이므로 클래스는 무시(class-agnostic)한다.
"""
import cv2
import numpy as np
import onnxruntime

from ..utils.logging import get_logger

logger = get_logger(__name__)


def preproc(img, input_size, swap=(2, 0, 1)):
    """레터박스(114 패딩) 전처리. deego-jetson preproc 계승. 반환: (chw_float32, ratio)."""
    if len(img.shape) == 3:
        padded_img = np.ones((input_size[0], input_size[1], 3), dtype=np.uint8) * 114
    else:
        padded_img = np.ones(input_size, dtype=np.uint8) * 114

    r = min(input_size[0] / img.shape[0], input_size[1] / img.shape[1])
    resized_img = cv2.resize(
        img,
        (int(img.shape[1] * r), int(img.shape[0] * r)),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.uint8)
    padded_img[: int(img.shape[0] * r), : int(img.shape[1] * r)] = resized_img

    padded_img = padded_img.transpose(swap)
    padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
    return padded_img, r


def demo_postprocess(outputs, img_size, p6=False):
    """YOLOX 공식 데모 디코딩: grid + stride 적용 (decode_in_model=False 인 export 대비)."""
    grids = []
    expanded_strides = []
    strides = [8, 16, 32] if not p6 else [8, 16, 32, 64]

    hsizes = [img_size[0] // s for s in strides]
    wsizes = [img_size[1] // s for s in strides]

    for hsize, wsize, stride in zip(hsizes, wsizes, strides):
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((1, grid.shape[1], 1), stride))

    grids = np.concatenate(grids, 1)
    expanded_strides = np.concatenate(expanded_strides, 1)
    outputs[..., :2] = (outputs[..., :2] + grids) * expanded_strides
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * expanded_strides
    return outputs


def _nms(boxes, scores, nms_thr):
    """단일 클래스 NMS (numpy). boxes: (N,4) xyxy."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= nms_thr)[0]
        order = order[inds + 1]
    return keep


class YoloxOnnxDetector:
    def __init__(self, weights, input_size=(512, 640), conf_thre=0.5, nms_thre=0.3,
                 decode_in_model=False, class_agnostic=True, fallback_full_frame=False,
                 device="cuda"):
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if device == "cuda" else ["CPUExecutionProvider"])
        self.session = onnxruntime.InferenceSession(weights, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

        # ONNX 입력 shape (N,C,H,W) 에서 H,W 자동 감지, 동적이면 config fallback
        ishape = self.session.get_inputs()[0].shape
        h, w = ishape[2], ishape[3]
        if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
            self.input_size = (h, w)
        else:
            self.input_size = tuple(input_size)
        logger.info("YOLOX 입력 크기: %s (providers=%s)", self.input_size,
                    self.session.get_providers())

        self.conf_thre = conf_thre
        self.nms_thre = nms_thre
        self.decode_in_model = decode_in_model
        self.class_agnostic = class_agnostic
        self.fallback_full_frame = fallback_full_frame

    def detect(self, img_bgr):
        """전체 프레임(BGR) -> [(x1,y1,x2,y2,score), ...] (원본 좌표계)."""
        chw, ratio = preproc(img_bgr, self.input_size)
        inp = chw[None, ...]  # (1,C,H,W)
        outputs = self.session.run(None, {self.input_name: inp})[0]

        if not self.decode_in_model:
            outputs = demo_postprocess(outputs, self.input_size)

        pred = outputs[0]  # (num_anchors, 5+num_classes)
        boxes_xywh = pred[:, :4]
        obj_conf = pred[:, 4]
        class_scores = pred[:, 5:]

        cls_conf = class_scores.max(axis=1)
        scores = obj_conf * cls_conf
        cls_idx = class_scores.argmax(axis=1)

        # center(xywh) -> corner(xyxy)
        boxes = np.empty_like(boxes_xywh)
        boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2
        boxes /= ratio  # 원본 좌표 복원

        mask = scores >= self.conf_thre
        boxes, scores, cls_idx = boxes[mask], scores[mask], cls_idx[mask]
        if boxes.shape[0] == 0:
            return []

        if self.class_agnostic:
            keep = _nms(boxes, scores, self.nms_thre)
        else:  # 클래스별 NMS: 클래스 인덱스로 좌표를 오프셋
            offset = cls_idx.astype(np.float32) * (boxes.max() + 1)
            keep = _nms(boxes + offset[:, None], scores, self.nms_thre)

        results = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            if x2 > x1 and y2 > y1:
                results.append((float(x1), float(y1), float(x2), float(y2), float(scores[i])))
        return results

    def detect_and_crop_best(self, img_bgr):
        """최고 신뢰도 bbox 1개를 크롭해 RGB ndarray 반환 (프레임당 객체 1개 가정).
        검출 없으면 fallback 설정에 따라 전체 프레임 또는 None 반환."""
        dets = self.detect(img_bgr)
        h, w = img_bgr.shape[:2]
        if not dets:
            if self.fallback_full_frame:
                return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            return None

        x1, y1, x2, y2, _ = max(dets, key=lambda d: d[4])
        x1 = max(0, int(round(x1)))
        y1 = max(0, int(round(y1)))
        x2 = min(w, int(round(x2)))
        y2 = min(h, int(round(y2)))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = img_bgr[y1:y2, x1:x2]
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
