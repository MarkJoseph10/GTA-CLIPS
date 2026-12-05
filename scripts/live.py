import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

def segments(timestamps: List[float], min_gap: float = 5.0) -> List[Tuple[float, float]]:
    """Group timestamps into segments, warn on gaps > min_gap seconds."""
    if not timestamps:
        return []
    
    timestamps = sorted(set(timestamps))
    segs = []
    start = timestamps[0]
    prev = timestamps[0]
    
    for ts in timestamps[1:]:
        if ts - prev > min_gap:
            logger.warning(f"Segment gap detected: {ts - prev:.1f}s between {prev} and {ts}")
            segs.append((start, prev))
            start = ts
        prev = ts
    
    segs.append((start, prev))
    return segs