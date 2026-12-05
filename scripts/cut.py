import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

def game_offset(template_path: str, frame) -> Optional[Tuple[int, int]]:
    """Find template in frame using OpenCV. Returns (x, y) or None."""
    try:
        import cv2
    except ImportError:
        logger.warning("OpenCV not installed; game_offset() unavailable")
        return None
    
    try:
        template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
        if template is None:
            logger.warning(f"Template not found: {template_path}")
            return None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        
        if max_val > 0.7:
            return max_loc
        return None
    except Exception as e:
        logger.warning(f"game_offset failed: {e}")
        return None