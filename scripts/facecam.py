import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Model paths in order of preference
MODEL_PATHS = [
    os.path.join(os.path.dirname(__file__), "..", "models", "face_detection_yunet_2023mar.onnx"),
    os.path.join(os.path.dirname(__file__), "..", "models", "face_detection_yunet_2022mar.onnx"),
    os.path.join(os.path.dirname(__file__), "..", "models", "face_detection_yunet_2021dec.onnx"),
]

def model_path() -> Optional[str]:
    """Find and verify a working YuNet model file with retries."""
    for attempt in range(3):
        for path in MODEL_PATHS:
            abs_path = os.path.abspath(path)
            if os.path.exists(abs_path) and os.path.getsize(abs_path) > 100000:
                try:
                    import cv2
                    model = cv2.FaceDetectorYN.create(abs_path, "", (320, 320))
                    if model is not None:
                        logger.info(f"Loaded YuNet model: {abs_path}")
                        return abs_path
                except Exception as e:
                    logger.warning(f"Model load failed (attempt {attempt+1}): {e}")
        if attempt < 2:
            import time
            time.sleep(1 * (attempt + 1))
    logger.error("No valid YuNet model found after retries")
    return None


def detect_faces(frame, model_path: str, conf_threshold: float = 0.6):
    """Detect faces in a frame using YuNet."""
    import cv2
    h, w = frame.shape[:2]
    detector = cv2.FaceDetectorYN.create(model_path, "", (w, h))
    detector.setScoreThreshold(conf_threshold)
    _, faces = detector.detect(frame)
    return faces if faces is not None else []