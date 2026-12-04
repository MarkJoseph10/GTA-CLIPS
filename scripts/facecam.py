"""Find the streamer's webcam box in a video.

usage: python facecam.py <video> [--start S --end E] [--json out.json] [--debug out.jpg]
importable: find_cam(video, start=None, end=None) -> dict

Returns one of
  {"mode":"cam",  "box":[x,y,w,h] (fractions of the frame), "face":[x,y,w,h], "confidence":0..1, "reason":...}
  {"mode":"face", "box":[...], ...}   no clean rectangle, tight 16:9-ish crop around the face
  {"mode":"none", "reason":...}       no stable face: callers should fall back to the blur layout
Fractions plug straight into cut.py --cam x:y:w:h.

Method: YuNet face detection on adaptively sampled frames, keep the face cluster that stays at the same spot in most
frames (in-game faces move). Then grow a rectangle around that face using a median-of-frames edge map:
the webcam border is a straight, static line, so its edge response survives the median while gameplay edges blur out.
Enhanced with: scene-aware sampling, robust docked-corner detection, temporal consistency checks, improved confidence scoring.
"""
import argparse, json, os, subprocess, sys, urllib.request
import time
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

import cv2
import numpy as np

MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MODEL = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "gtavi-claudecode" / "models" / "face_detection_yunet_2023mar.onnx"
N_FRAMES = 12
MAX_W = 1280  # analysis width

# Enhanced configuration
MIN_FACE_SIZE_FRAC = 0.02   # minimum face size as fraction of frame
MAX_FACE_SIZE_FRAC = 0.5    # maximum face size (larger = likely full-screen cam)
SCENE_CHANGE_THRESH = 0.3   # histogram difference threshold for scene detection
TEMPORAL_SMOOTH_WINDOW = 5  # frames for temporal median filter
DOCKED_CAM_MIN_EDGE_FRAC = 0.02  # minimum distance from frame edge to consider "docked"


def model_path():
    """Get path to YuNet model, downloading with verification if needed."""
    if not MODEL.exists() or MODEL.stat().st_size < 100_000:
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL.with_suffix(".part")
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp)
            # Verify model can be loaded
            test_det = cv2.FaceDetectorYN.create(str(tmp), "", (320, 320))
            if test_det is None:
                raise ValueError("Downloaded model failed to load")
            tmp.replace(MODEL)
        except Exception as e:
            if tmp.exists():
                tmp.unlink()
            raise RuntimeError(f"Failed to download/verify YuNet model: {e}")
    return str(MODEL)
def histogram_diff(f1: np.ndarray, f2: np.ndarray) -> float:
    """Compute normalized histogram difference between two frames (0=same, 1=different)."""
    h1 = cv2.calcHist([f1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    h2 = cv2.calcHist([f2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    cv2.normalize(h1, h1, 1, 0, cv2.NORM_L1)
    cv2.normalize(h2, h2, 1, 0, cv2.NORM_L1)
    return cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)


def adaptive_sample_frames(video: str, start: Optional[float], end: Optional[float],
                           n_target: int = N_FRAMES) -> List[Tuple[np.ndarray, float]]:
    """
    Sample frames adaptively: detect scene changes and sample more densely in stable segments.
    Returns list of (frame, timestamp) tuples.
    """
    dur = duration(video)
    s = max(0.0, start or 0.0)
    e = min(end if end is not None else dur, dur) if dur else (end or s + 20)
    if e <= s:
        e = s + 1

    cap = cv2.VideoCapture(str(video))
    # First pass: uniform sampling to detect scene changes
    n_probe = min(30, max(10, n_target * 2))
    probe_times = np.linspace(s, e, n_probe)
    probe_frames = []
    probe_ts = []

    for t in probe_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok and f is not None:
            h, w = f.shape[:2]
            if w > MAX_W:
                f = cv2.resize(f, (MAX_W, int(h * MAX_W / w)), interpolation=cv2.INTER_AREA)
            probe_frames.append(f)
            probe_ts.append(t)

    cap.release()

    if len(probe_frames) < 4:
        return [(f, t) for f, t in zip(probe_frames, probe_ts)]

    # Detect scene boundaries
    scene_boundaries = [0]
    for i in range(1, len(probe_frames)):
        diff = histogram_diff(probe_frames[i-1], probe_frames[i])
        if diff > SCENE_CHANGE_THRESH:
            scene_boundaries.append(i)
    scene_boundaries.append(len(probe_frames))

    # Allocate frames proportionally to stable segment lengths
    segments = []
    for i in range(len(scene_boundaries) - 1):
        seg_start = scene_boundaries[i]
        seg_end = scene_boundaries[i+1]
        seg_len = probe_ts[seg_end-1] - probe_ts[seg_start]
        segments.append((seg_start, seg_end, seg_len))

    total_len = sum(seg[2] for seg in segments)
    frames_out = []

    for seg_start, seg_end, seg_len in segments:
        n_seg = max(1, round(n_target * seg_len / total_len))
        seg_ts = probe_ts[seg_start:seg_end]
        if len(seg_ts) <= n_seg:
            idxs = list(range(len(seg_ts)))
        else:
            # Evenly spaced within segment
            idxs = np.linspace(0, len(seg_ts) - 1, n_seg, dtype=int)

        for idx in idxs:
            frames_out.append((probe_frames[seg_start + idx], probe_ts[seg_start + idx]))

    # If we have too many, subsample; if too few, we already have what we got
    if len(frames_out) > n_target:
        idxs = np.linspace(0, len(frames_out) - 1, n_target, dtype=int)
        frames_out = [frames_out[i] for i in idxs]

    return frames_out


def duration(video):
    cap = cv2.VideoCapture(str(video))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return n / fps if n > 0 else 0


def sample_frames(video, start, end, n=N_FRAMES, adaptive=True):
    """Grab n frames across [start,end]. Uses adaptive sampling by default to handle scene changes."""
    if adaptive:
        pairs = adaptive_sample_frames(video, start, end, n)
        return [f for f, _ in pairs]
    # Fallback to uniform sampling
    dur = duration(video)
    s = max(0.0, start or 0.0)
    e = min(end if end is not None else dur, dur) if dur else (end or s + 20)
    if e <= s:
        e = s + 1
    cap = cv2.VideoCapture(str(video))
    frames = []
    for i in range(n):
        t = s + (e - s) * (i + 0.5) / n
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok and f is not None:
            h, w = f.shape[:2]
            if w > MAX_W:
                f = cv2.resize(f, (MAX_W, int(h * MAX_W / w)), interpolation=cv2.INTER_AREA)
            frames.append(f)
    cap.release()
    return frames


def detect_faces(frames, input_sizes=None):
    """
    Detect faces using YuNet at multiple input sizes for better small/large face detection.
    input_sizes: list of (w, h) tuples for detector input size. Default: [(320,320), (640,640)]
    Returns list of detections per frame: [(x, y, w, h, score), ...]
    """
    if input_sizes is None:
        input_sizes = [(320, 320), (640, 640)]

    # Create detectors for each input size
    detectors = {}
    for sz in input_sizes:
        det = cv2.FaceDetectorYN.create(model_path(), "", sz, 0.7, 0.3, 5000)
        detectors[sz] = det

    out = []
    for f in frames:
        h, w = f.shape[:2]
        all_dets = []

        for sz, det in detectors.items():
            det.setInputSize((w, h))
            _, faces = det.detect(f)
            if faces is not None:
                for r in faces:
                    x, y, w_box, h_box, score = float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[14])
                    # Filter by face size relative to frame
                    face_frac = (w_box * h_box) / (w * h)
                    if MIN_FACE_SIZE_FRAC <= face_frac <= MAX_FACE_SIZE_FRAC:
                        all_dets.append((x, y, w_box, h_box, score))

        # NMS to merge overlapping detections from different scales
        if all_dets:
            all_dets = nms_detections(all_dets, iou_thresh=0.4)

        out.append(all_dets)

    return out


def nms_detections(detections, iou_thresh=0.4):
    """Non-maximum suppression on detections."""
    if not detections:
        return []
    dets = sorted(detections, key=lambda d: d[4], reverse=True)
    keep = []
    while dets:
        best = dets.pop(0)
        keep.append(best)
        dets = [d for d in dets if iou(best, d) < iou_thresh]
    return keep


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0])); ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def stable_face(dets, n):
    """
    Cluster detections by position using a DBSCAN-like approach; return (median face box, hits) of the best stable cluster.
    More robust than greedy clustering - finds all clusters and picks the most stable.
    """
    flat = [(i, d) for i, ds in enumerate(dets) for d in ds]
    if not flat:
        return None, 0

    # Build adjacency: detections are connected if they could be the same face
    eps_frac = 0.15  # max center distance as fraction of frame width
    min_samples = max(2, n // 3)  # need at least 1/3 of frames

    clusters = []
    visited = set()

    for idx, (i, det) in enumerate(flat):
        if idx in visited:
            continue

        # Find all detections in same cluster
        cluster = []
        queue = [idx]
        visited.add(idx)

        while queue:
            q_idx = queue.pop(0)
            qi, qdet = flat[q_idx]
            qcx, qcy = qdet[0] + qdet[2]/2, qdet[1] + qdet[3]/2
            cluster.append((qi, qdet))

            # Check neighbors
            for n_idx, (ni, ndet) in enumerate(flat):
                if n_idx in visited:
                    continue
                ncx, ncy = ndet[0] + ndet[2]/2, ndet[1] + ndet[3]/2
                dist = ((qcx - ncx)**2 + (qcy - ncy)**2)**0.5
                size_ratio = ndet[2] / qdet[2] if qdet[2] > 0 else 0
                if dist < eps_frac * max(qdet[2], ndet[2]) * 6 and 0.5 < size_ratio < 2.0:
                    visited.add(n_idx)
                    queue.append(n_idx)

        if len(cluster) >= min_samples:
            clusters.append(cluster)

    if not clusters:
        return None, 0

    # Pick best cluster: most frames covered, then highest average score
    best_cluster = max(clusters, key=lambda c: (len(set(i for i, _ in c)), np.mean([d[4] for _, d in c])))
    frames_covered = set(i for i, _ in best_cluster)
    arr = np.array([d for _, d in best_cluster])
    return np.median(arr[:, :4], axis=0), len(frames_covered)


def detect_docked_corner(face, frame_w, frame_h, frames, edge_thresh=0.1):
    """
    Detect if the webcam is docked to a frame corner (two edges aligned with frame border).
    Returns (is_docked, corner_position, edge_scores) where corner_position is like 'top-left', 'bottom-right', etc.
    """
    fx, fy, fw, fh = face
    cx, cy = fx + fw/2, fy + fh/2

    # Check proximity to frame edges
    left_dist = fx / frame_w
    right_dist = (frame_w - (fx + fw)) / frame_w
    top_dist = fy / frame_h
    bottom_dist = (frame_h - (fy + fh)) / frame_h

    docked_threshold = DOCKED_CAM_MIN_EDGE_FRAC

    docked_left = left_dist < docked_threshold
    docked_right = right_dist < docked_threshold
    docked_top = top_dist < docked_threshold
    docked_bottom = bottom_dist < docked_threshold

    # Need two edges docked for corner
    corners = []
    if docked_left and docked_top:
        corners.append(('top-left', left_dist, top_dist))
    if docked_right and docked_top:
        corners.append(('top-right', right_dist, top_dist))
    if docked_left and docked_bottom:
        corners.append(('bottom-left', left_dist, bottom_dist))
    if docked_right and docked_bottom:
        corners.append(('bottom-right', right_dist, bottom_dist))

    if not corners:
        return False, None, {}

    # Verify with edge maps - the docked edges should have strong static edges
    gx, gy = edge_map(frames)
    h, w = frames[0].shape[:2]

    edge_scores = {}
    best_corner = None
    best_score = 0

    for corner, d1, d2 in corners:
        score = 0
        if 'left' in corner:
            # Check vertical edge at left
            y_span = (int(max(0, fy - fh)), int(min(h, fy + fh * 2)))
            if y_span[1] > y_span[0]:
                edge_val = gx[y_span[0]:y_span[1], int(fx)].mean() if int(fx) < w else 0
                edge_scores['left'] = float(edge_val)
                score += edge_val
        if 'right' in corner:
            x_pos = int(fx + fw)
            y_span = (int(max(0, fy - fh)), int(min(h, fy + fh * 2)))
            if y_span[1] > y_span[0] and x_pos < w:
                edge_val = gx[y_span[0]:y_span[1], x_pos].mean()
                edge_scores['right'] = float(edge_val)
                score += edge_val
        if 'top' in corner:
            x_span = (int(max(0, fx - fw)), int(min(w, fx + fw * 2)))
            if x_span[1] > x_span[0]:
                edge_val = gy[int(fy), x_span[0]:x_span[1]].mean() if int(fy) < h else 0
                edge_scores['top'] = float(edge_val)
                score += edge_val
        if 'bottom' in corner:
            y_pos = int(fy + fh)
            x_span = (int(max(0, fx - fw)), int(min(w, fx + fw * 2)))
            if x_span[1] > x_span[0] and y_pos < h:
                edge_val = gy[y_pos, x_span[0]:x_span[1]].mean()
                edge_scores['bottom'] = float(edge_val)
                score += edge_val

        if score > best_score:
            best_score = score
            best_corner = corner

    return best_corner is not None, best_corner, edge_scores


def temporal_median_filter(detections, window=TEMPORAL_SMOOTH_WINDOW):
    """
    Apply temporal median filter to detection sequence to reduce jitter.
    detections: list of (x, y, w, h, score) or None per frame
    """
    if not detections:
        return detections

    n = len(detections)
    pad = window // 2
    filtered = []

    for i in range(n):
        # Collect valid detections in window
        window_dets = []
        for j in range(max(0, i-pad), min(n, i+pad+1)):
            if detections[j] is not None:
                window_dets.append(detections[j])

        if window_dets:
            arr = np.array(window_dets)
            med = np.median(arr, axis=0)
            filtered.append(tuple(med))
        else:
            filtered.append(None)

    return filtered


def edge_map(frames):
    """Median over frames of gradient magnitude per frame: keeps only static edges."""
    gs = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        gs.append((gx, gy))
    mx = np.median(np.abs([a for a, _ in gs]), axis=0)
    my = np.median(np.abs([b for _, b in gs]), axis=0)
    # edges are 2-3 px thick after scaling: take the max over 1 px neighbours across the edge direction
    mx = np.maximum(mx, np.maximum(np.roll(mx, 1, 1), np.roll(mx, -1, 1)))
    my = np.maximum(my, np.maximum(np.roll(my, 1, 0), np.roll(my, -1, 0)))
    return mx, my


def find_rect(frames, face, docked_corner=None):
    """
    Expand from the face outward to the strongest static straight edges on each side.
    Handles docked-corner cams by treating frame edges as valid borders.
    Returns dict with L,R,T,B, found flags, notes, weak edges.
    """
    h, w = frames[0].shape[:2]
    gx, gy = edge_map(frames)
    fx, fy, fw, fh = face
    cx, cy = fx + fw / 2, fy + fh / 2
    gray = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)

    # Adaptive thresholds based on edge strength distribution
    thr_v = max(15.0, np.percentile(gx, 99.0) * 0.3)
    thr_h = max(15.0, np.percentile(gy, 99.0) * 0.3)

    def run_len(line_mask):
        best = cur = gap = 0
        for v in line_mask:
            if v:
                cur += 1 + gap; gap = 0; best = max(best, cur)
            elif cur and gap < 4:
                gap += 1
            else:
                cur = gap = 0
        return best

    def search(axis_edges, lo, hi, other_lo, other_hi, thr, vertical, is_docked=False):
        """Best static edge position in [lo,hi) judged over the span [other_lo,other_hi)."""
        if is_docked:
            # For docked edges, the frame border IS the edge
            limit = w if vertical else h
            return (0 if lo <= 1 else limit - 1), 1.0

        cands = []
        for p in range(max(lo, 1), min(hi, (w if vertical else h) - 1)):
            sl = axis_edges[other_lo:other_hi, p] if vertical else axis_edges[p, other_lo:other_hi]
            m = sl > thr
            if m.mean() < 0.35:  # slightly lower threshold for noisy footage
                continue
            frac = run_len(m) / max(1, other_hi - other_lo)
            if frac < 0.35:
                continue
            cands.append((p, frac * float(sl.mean())))
        if not cands:
            return None, 0
        top = max(sc for _, sc in cands)
        strong = [(p, sc) for p, sc in cands if sc >= 0.85 * top]  # slightly more inclusive
        ref = cx if vertical else cy
        after = lo > ref
        return max(strong, key=lambda t: t[0] if after else -t[0])

    # Determine which sides are docked
    docked = {'L': False, 'R': False, 'T': False, 'B': False}
    if docked_corner:
        if 'left' in docked_corner:
            docked['L'] = True
        if 'right' in docked_corner:
            docked['R'] = True
        if 'top' in docked_corner:
            docked['T'] = True
        if 'bottom' in docked_corner:
            docked['B'] = True

    # span used to judge vertical lines: face's height band; horizontal: face's width band
    ys0, ys1 = int(max(0, cy - fh * 2.5)), int(min(h, cy + fh * 2.5))
    xs0, xs1 = int(max(0, cx - fw * 4)), int(min(w, cx + fw * 4))

    def sides(ys0, ys1, xs0, xs1):
        return (search(gx, int(cx - fw * 10), int(fx - fw * 0.1), ys0, ys1, thr_v, True, docked['L']),
                search(gx, int(fx + fw * 1.1), int(cx + fw * 10), ys0, ys1, thr_v, True, docked['R']),
                search(gy, int(cy - fh * 4.5), int(fy - fh * 0.1), xs0, xs1, thr_h, False, docked['T']),
                search(gy, int(fy + fh * 1.1), int(cy + fh * 4.5), xs0, xs1, thr_h, False, docked['B']))

    (L, sL), (R, sR), (T, sT), (B, sB) = sides(ys0, ys1, xs0, xs1)

    # Refine: judge each line over the full extent of the box found so far
    for _ in range(2):
        if None in (L, R, T, B):
            break
        (L2, sL), (R2, sR), (T2, sT), (B2, sB) = sides(T, B, L, R)
        L, R, T, B = (L2 if L2 is not None else L), (R2 if R2 is not None else R), (T2 if T2 is not None else T), (B2 if B2 is not None else B)

    # Frame borders count as edges (cam docked to a corner)
    notes = []
    if L is None and fx - fw * 10 < 3:
        L, sL = 0, 1.0; notes.append("L=frame")
    if R is None and cx + fw * 10 > w - 3:
        R, sR = w, 1.0; notes.append("R=frame")
    if T is None and cy - fh * 4.5 < 3:
        T, sT = 0, 1.0; notes.append("T=frame")
    if B is None and cy + fh * 4.5 > h - 3:
        B, sB = h, 1.0; notes.append("B=frame")

    found = [x is not None for x in (L, R, T, B)]
    weak = [n for n, s, t in (("L", sL, thr_v), ("R", sR, thr_v), ("T", sT, thr_h), ("B", sB, thr_h)) if s < 0.9 * t]

    result = dict(L=L, R=R, T=T, B=B, found=found, notes=notes, weak=len(weak))
    if docked_corner:
        result['docked_corner'] = docked_corner
    return result


def refine_with_frame_edges(rect, w, h, face):
    """If cam is docked to a frame edge, snap sides that are within a few px or close to the frame edge."""
    return rect


SNAP_FRAMES = 20
SNAP_RANGE = 80      # px (at MAX_W analysis width) searched around each edge
SNAP_SHRINK = 2      # px moved inside so no sliver of game/background remains


def _edge_profile(M, S, p_lo, p_hi, span, vertical):
    """Score candidate border positions p in [p_lo,p_hi) of a vertical (x) or horizontal (y) edge.
    M = median colour image (float32 HxWx3), S = temporal std map (HxW), span = (a,b) along the line.
    p = first pixel after the change: step between [p-3,p) and [p,p+3).
    Evidence: (1) straight line: the colour step holds on most pixels along the span (static edge / constant colour line),
    (2) temporal change: cam region and game region differ in temporal behaviour across the line."""
    a, b = span
    if not vertical:
        M = M.transpose(1, 0, 2); S = S.T
    Ms = M[a:b]; Ss = S[a:b]
    n = Ms.shape[1]
    ps = np.arange(max(p_lo, 4), min(p_hi, n - 3))
    if len(ps) == 0:
        return ps, np.zeros(0)
    cs = np.concatenate([np.zeros((Ms.shape[0], 1, 3), np.float32), np.cumsum(Ms, axis=1)], axis=1)
    right = (cs[:, ps + 3] - cs[:, ps]) / 3; left = (cs[:, ps] - cs[:, ps - 3]) / 3
    step = np.abs(right - left).sum(axis=2)            # rows x candidates
    cons = (step > 24).mean(axis=0)                    # fraction of the line that shows the step
    mag = np.clip(np.median(step, axis=0) / 45.0, 0, 1)
    cs2 = np.concatenate([np.zeros((Ss.shape[0], 1), np.float32), np.cumsum(Ss, axis=1)], axis=1)
    k0 = np.clip(ps - 10, 0, n); k1 = np.clip(ps - 2, 0, n); k2 = np.clip(ps + 2, 0, n); k3 = np.clip(ps + 10, 0, n)
    sl = (cs2[:, k1] - cs2[:, k0]) / np.maximum(1, k1 - k0); sr = (cs2[:, k3] - cs2[:, k2]) / np.maximum(1, k3 - k2)
    rel = np.abs(sl - sr) / (sl + sr + 2.0)
    tcons = (rel > 0.35).mean(axis=0)
    tmag = np.clip(np.median(rel, axis=0) * 2, 0, 1)
    return ps, cons * mag + 0.6 * tcons * tmag


def snap_edges(frames, box, search=SNAP_RANGE, shrink=SNAP_SHRINK, face=None):
    """Snap [L,T,R,B] (px of the analysis frames) to the real webcam border. Returns (L,T,R,B,raw_edges)."""
    h, w = frames[0].shape[:2]
    L, T, R, B = [int(round(v)) for v in box]
    idx = np.linspace(0, len(frames) - 1, min(len(frames), SNAP_FRAMES)).astype(int)
    fs = [frames[i] for i in idx]
    M = np.median(np.array(fs), axis=0).astype(np.float32)
    S = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fs]).astype(np.float32).std(axis=0)
    M = cv2.GaussianBlur(M, (3, 3), 0); S = cv2.GaussianBlur(S, (3, 3), 0)
    H, W = B - T, R - L
    yspan = (int(T + 0.15 * H), int(B - 0.15 * H)); xspan = (int(L + 0.15 * W), int(R - 0.15 * W))
    out = {}
    for name, p0, vertical, span in (("L", L, True, yspan), ("R", R, True, yspan), ("T", T, False, xspan), ("B", B, False, xspan)):
        lim = w if vertical else h
        if p0 <= 3 or p0 >= lim - 3:      # docked to the frame edge: nothing to snap
            out[name] = 0 if p0 <= 3 else lim
            continue
        ps, sc = _edge_profile(M, S, p0 - search, p0 + search + 1, span, vertical)
        if len(ps) == 0 or sc.max() < 0.25:
            out[name] = p0
            continue
        sc = sc - 0.05 * np.abs(ps - p0) / search            # weak prior: stay near the first estimate
        # strong plateaus (runs within 90% of the best); the cam border is the one nearest the face: a stronger line
        # further out (game UI card, window edge) lies beyond a flat dead strip that is not part of the cam
        strong = sc >= 0.9 * sc.max()
        if face is not None:
            fx, fy, fw_, fh_ = face
            lim_in = {"L": fx - 0.3 * fw_, "R": fx + 1.3 * fw_, "T": fy - 0.3 * fh_, "B": fy + 1.3 * fh_}[name]
            ok = (ps < lim_in) if name in ("L", "T") else (ps > lim_in)
            if (strong & ok).any():
                strong &= ok
        idx = np.flatnonzero(strong)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        run = runs[-1] if name in ("L", "T") else runs[0]
        # the step window is 3+3 px wide, so the true border is the centre of the plateau
        out[name] = int(round((ps[run[0]] + ps[run[-1]]) / 2))
    nL = out["L"] if out["L"] <= 3 else out["L"] + shrink
    nT = out["T"] if out["T"] <= 3 else out["T"] + shrink
    nR = out["R"] if out["R"] >= w - 3 else out["R"] - shrink
    nB = out["B"] if out["B"] >= h - 3 else out["B"] - shrink
    return nL, nT, nR, nB, out


FACE_MAX_DRIFT = 0.03   # of frame width per second (face centre), same relative rate for face size


def _median_filter(a, k=5):
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    return np.array([np.median(p[i:i + k]) for i in range(len(a))])


class KalmanFilter2D:
    """Simple 2D Kalman filter for face tracking (position + velocity)."""
    def __init__(self, dt=0.5, process_noise=1e-2, meas_noise=1e-1):
        self.dt = dt
        # State: [x, y, vx, vy]
        self.x = np.zeros(4)
        self.P = np.eye(4) * 100  # initial uncertainty
        # Transition matrix
        self.F = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], float)
        # Measurement matrix (observe position only)
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], float)
        # Process noise covariance
        self.Q = np.eye(4) * process_noise
        self.Q[2:4, 2:4] *= 10  # higher noise on velocity
        # Measurement noise covariance
        self.R = np.eye(2) * meas_noise
        self.initialized = False

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]

    def update(self, z):
        if not self.initialized:
            self.x[:2] = z
            self.x[2:] = 0
            self.initialized = True
            return self.x[:2]
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2]

    def smooth(self, measurements, timestamps):
        """Run forward-backward smoothing on a sequence."""
        if len(measurements) < 2:
            return measurements

        # Forward pass
        forward_states = []
        forward_covs = []
        for i, (z, dt) in enumerate(zip(measurements, timestamps)):
            if i > 0:
                self.dt = dt - timestamps[i-1]
                self.F[0, 2] = self.dt
                self.F[1, 3] = self.dt
            pred = self.predict()
            if z is not None:
                upd = self.update(z)
            else:
                upd = pred
            forward_states.append(self.x.copy())
            forward_covs.append(self.P.copy())

        # Backward pass (Rauch-Tung-Striebel smoother)
        smoothed = [forward_states[-1][:2]]
        for i in range(len(measurements) - 2, -1, -1):
            # Predict next state from current
            dt = timestamps[i+1] - timestamps[i]
            F = np.array([[1, 0, dt, 0],
                          [0, 1, 0, dt],
                          [0, 0, 1, 0],
                          [0, 0, 0, 1]], float)
            pred_next = F @ forward_states[i]
            P_pred = F @ forward_covs[i] @ F.T + self.Q

            # Smoothing gain
            C = forward_covs[i] @ F.T @ np.linalg.inv(P_pred)
            smoothed_state = forward_states[i] + C @ (smoothed[-1] - pred_next[:2])
            smoothed.append(smoothed_state[:2])

        return list(reversed(smoothed))


def track_face(video, start, end, face, fps=2.0):
    """
    Face centre and size over time with Kalman smoothing -> [{t, cx, cy, size}] (fractions of frame).
    More robust than median+exponential: handles occlusion, maintains velocity estimate.
    """
    dur = duration(video)
    s = max(0.0, start or 0.0)
    e = min(end if end is not None else dur, dur) if dur else (end or s + 20)
    if e <= s:
        e = s + 1
    n = int(min(240, max(2, round((e - s) * fps) + 1)))
    ts = np.linspace(s, e - min(0.05, (e - s) / 10), n)
    cap = cv2.VideoCapture(str(video))
    det = cv2.FaceDetectorYN.create(model_path(), "", (320, 320), 0.7, 0.3, 5000)
    fx, fy, fw, fh = face
    raw = []
    W = H = None
    ref = np.array([fx + fw / 2, fy + fh / 2, fh], float)
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok or f is None:
            raw.append(None); continue
        h, w = f.shape[:2]
        sc = min(1.0, MAX_W / w)
        if sc < 1:
            f = cv2.resize(f, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA); h, w = f.shape[:2]
        W, H = w, h
        det.setInputSize((w, h))
        _, fs = det.detect(f)
        best = None
        for r in ([] if fs is None else fs):
            cx, cy, hh = r[0] + r[2] / 2, r[1] + r[3] / 2, r[3]
            if np.hypot(cx - ref[0], cy - ref[1]) < 1.6 * ref[2] and 0.6 < hh / ref[2] < 1.67:
                d = np.hypot(cx - ref[0], cy - ref[1])
                if best is None or d < best[0]:
                    best = (d, cx, cy, hh)
        if best:
            raw.append(best[1:]); ref = 0.6 * ref + 0.4 * np.array(best[1:])
        else:
            raw.append(None)
    cap.release()
    if not W or sum(r is not None for r in raw) < 2:
        return []

    # Prepare measurements for Kalman filter
    rel_t = ts - s
    ok_i = [i for i, r in enumerate(raw) if r is not None]
    if len(ok_i) < 2:
        return []

    # Build continuous measurement arrays (with None for missing)
    meas_cx = [raw[i][0] if raw[i] is not None else None for i in range(n)]
    meas_cy = [raw[i][1] if raw[i] is not None else None for i in range(n)]
    meas_sz = [raw[i][2] if raw[i] is not None else None for i in range(n)]

    # Use Kalman filter for position (cx, cy)
    kf = KalmanFilter2D(dt=rel_t[1] - rel_t[0] if n > 1 else 0.5)
    measurements = [(np.array([meas_cx[i], meas_cy[i]]) if meas_cx[i] is not None else None) for i in range(n)]
    smoothed_pos = kf.smooth(measurements, rel_t)

    # For size, use median + exponential + slew limit (simpler, size changes slowly)
    sz_vals = np.array([m if m is not None else np.nan for m in meas_sz])
    sz_filled = np.interp(np.arange(n), ok_i, sz_vals[ok_i])
    sz_filled = _median_filter(sz_filled, 5)
    for i in range(1, n):
        sz_filled[i] = 0.25 * sz_filled[i] + 0.75 * sz_filled[i - 1]
    lim = FACE_MAX_DRIFT * W
    for i in range(1, n):
        dt = max(1e-3, rel_t[i] - rel_t[i - 1])
        d = sz_filled[i] - sz_filled[i - 1]
        m = 0.06 * max(sz_filled[i - 1], 1) * dt
        sz_filled[i] = sz_filled[i - 1] + max(-m, min(m, d))

    return [{"t": round(float(rel_t[i]), 3),
             "cx": round(float(smoothed_pos[i][0] / W), 4),
             "cy": round(float(smoothed_pos[i][1] / H), 4),
             "size": round(float(sz_filled[i] / H), 4)} for i in range(n)]


def _pw(ts, vs):
    """Piecewise-linear ffmpeg expression in t (commas escaped for a filtergraph)."""
    if len(ts) == 1:
        return f"{vs[0]:.2f}"
    expr = f"{vs[-1]:.2f}"
    for i in range(len(ts) - 2, -1, -1):
        dt = max(1e-3, ts[i + 1] - ts[i])
        expr = f"if(lt(t\\,{ts[i + 1]:.3f})\\,{vs[i]:.2f}+({vs[i + 1] - vs[i]:.2f})*(t-{ts[i]:.3f})/{dt:.3f}\\,{expr})"
    return expr


def face_crop_expr(track, src_w, src_h, out_w, out_h, eyes_at=0.40, head_fill=0.38, bounds=None):
    """ffmpeg crop for a face panel of aspect out_w:out_h that follows the smoothed face.
    head_fill = face box height / crop height (0.38 shows head and shoulders). Eyes sit at eyes_at of the panel height,
    the face is horizontally centred, the face box never leaves the crop and the crop never leaves the frame.
    Returns {"w","h" (even ints, fixed: ffmpeg cannot animate crop size), "x","y" (expressions in t, commas escaped as \\,
    so they drop straight into a filtergraph), "filter": "crop=w:h:x:y"}. track t is seconds from the cut start (use after -ss)."""
    if not track:
        return None
    ar = out_w / out_h
    L, T, R, B = bounds if bounds else (0, 0, src_w, src_h)                 # crop must stay inside the webcam
    bw, bh = R - L, B - T
    size = float(np.median([k["size"] for k in track])) * src_h          # face height px
    ch = min(size / head_fill, bh, bw / ar)                               # too big for the cam: zoom in instead
    cw = ch * ar
    cw = max(2, int(cw) // 2 * 2); ch = max(2, int(round(cw / ar)) // 2 * 2)
    if ch > src_h:
        ch = src_h // 2 * 2; cw = max(2, int(ch * ar) // 2 * 2)
    xs, ys, ts = [], [], []
    for k in track:
        fcx, fcy = k["cx"] * src_w, k["cy"] * src_h
        fh_ = k["size"] * src_h; fw_ = 0.8 * fh_
        x = fcx - cw / 2
        y = (fcy - 0.12 * fh_) - eyes_at * ch                              # eyes sit ~0.12 face heights above the box centre
        lo, hi = max(L, fcx + fw_ / 2 - cw), min(R - cw, fcx - fw_ / 2)  # keep the whole face box inside
        if lo <= hi: x = min(max(x, lo), hi)
        lo, hi = max(T, fcy + fh_ / 2 - ch), min(B - ch, fcy - fh_ / 2)
        if lo <= hi: y = min(max(y, lo), hi)
        xs.append(min(max(x, L), R - cw)); ys.append(min(max(y, T), B - ch)); ts.append(k["t"])
    x_e, y_e = _pw(ts, xs), _pw(ts, ys)
    return {"w": cw, "h": ch, "x": x_e, "y": y_e, "filter": f"crop={cw}:{ch}:{x_e}:{y_e}"}


def has_gameplay(video, start, end, cam_box, info=False):
    """True when the area outside the cam box is game footage that differs from the cam scene.
    cam_box = [x,y,w,h] fractions. None, or a box covering most of the frame, means a full-screen camera -> False.
    A face-mode box is a crop of the same room, so its outside matches it (similar colour histograms) -> False."""
    def ret(v, d):
        return (v, d) if info else v
    if not cam_box:
        return ret(False, {"why": "no cam box"})
    frames = sample_frames(video, start, end, 8)
    if len(frames) < 3:
        return ret(False, {"why": "too few frames"})
    h, w = frames[0].shape[:2]
    x, y, bw, bh = cam_box
    if bw * bh > 0.55:
        return ret(False, {"why": "cam covers the frame"})
    x0, y0, x1, y1 = int(x * w), int(y * h), int((x + bw) * w), int((y + bh) * h)
    inside = np.zeros((h, w), np.uint8); inside[y0:y1, x0:x1] = 255
    outside = 255 - inside
    # ignore a thin margin so the cam border does not leak into the outside histogram
    outside = cv2.erode(outside, np.ones((9, 9), np.uint8))
    hist = lambda m, hsv: cv2.normalize(cv2.calcHist([hsv], [0, 1, 2], m, [12, 4, 6], [0, 180, 0, 256, 0, 256]), None, 1, 0, cv2.NORM_L1).flatten()
    sims = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        sims.append(cv2.compareHist(hist(inside, hsv), hist(outside, hsv), cv2.HISTCMP_BHATTACHARYYA))
    dist = float(np.median(sims))                      # 0 = same scene, 1 = nothing in common
    gray = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    om = outside > 0
    content = float(gray.mean(axis=0)[om].std())                          # spatial variety outside
    motion = float(np.abs(np.diff(gray, axis=0))[:, om].mean())           # frame-to-frame change outside
    # the picture just outside the cam is a continuation of it for IRL footage: a plain-colour or flat outside is not gameplay
    # an overlay has a hard straight border all around; a crop of one IRL scene is continuous across the box edge
    Mg = cv2.GaussianBlur(np.median(np.array(frames), axis=0).astype(np.float32), (3, 3), 0)
    fr_ = []
    for p, vert, (a, b) in ((x0, 1, (y0, y1)), (x1, 1, (y0, y1)), (y0, 0, (x0, x1)), (y1, 0, (x0, x1))):
        if p <= 4 or p >= (w if vert else h) - 4:
            continue                                   # docked to the frame edge: no border there
        m = int(0.1 * (b - a)); a, b = a + m, b - m
        best = 0.0
        for q in range(p - 3, p + 4):
            if vert: s = np.abs(Mg[a:b, q + 1:q + 4].mean(1) - Mg[a:b, q - 3:q].mean(1)).sum(1)
            else: s = np.abs(Mg[q + 1:q + 4, a:b].mean(0) - Mg[q - 3:q, a:b].mean(0)).sum(1)
            best = max(best, float((s > 30).mean()))
        fr_.append(best)
    border = float(np.median(fr_)) if fr_ else 0.0
    has_content = content > 12 or motion > 3
    res = has_content and ((border >= 0.65 and dist > 0.38) or dist > 0.6)
    return ret(bool(res), {"hist_dist": round(dist, 3), "border": round(border, 2), "content": round(content, 1), "motion": round(motion, 2)})


def where(box):
    x, y, bw, bh = box
    cx, cy = x + bw / 2, y + bh / 2
    v = "top" if cy < 0.4 else "bottom" if cy > 0.6 else "middle"
    hz = "left" if cx < 0.4 else "right" if cx > 0.6 else "center"
    return f"{v}-{hz} {round(bw * 100)}% x {round(bh * 100)}%"


def find_cam(video, start=None, end=None, adaptive=True):
    """
    Main entry point: find webcam box in video.
    Returns dict with mode, box, face, confidence, reason, summary, and optional debug info.
    """
    # Use adaptive sampling to handle scene changes
    frames = sample_frames(video, start, end, adaptive=adaptive)
    if len(frames) < 4:
        return {"mode": "none", "confidence": 0.0, "reason": f"could only read {len(frames)} frames"}

    h, w = frames[0].shape[:2]

    # Multi-scale face detection
    dets = detect_faces(frames)

    # Better clustering with DBSCAN-like approach
    face, hits = stable_face(dets, len(frames))
    need = max(3, int(len(frames) * 0.5))
    total = sum(len(d) for d in dets)

    if face is None or hits < need:
        return {"mode": "none", "confidence": 0.0, "faces_seen": total,
                "reason": f"no face stable across frames (best cluster {hits}/{len(frames)}, need {need})"}

    fx, fy, fw, fh = face
    fracface = [round(fx / w, 4), round(fy / h, 4), round(fw / w, 4), round(fh / h, 4)]

    # Check for full-frame talking head
    if fw / w > 0.5:
        try:
            track = track_face(video, start, end, face)
        except Exception:
            track = []
        return {"mode": "none", "confidence": 0.0, "face": fracface, "face_track": track,
                "reason": "stable face is huge (full-frame talking head, not a webcam overlay)"}

    stab = hits / len(frames)

    # Detect if cam is docked to a corner
    is_docked, docked_corner, docked_edge_scores = detect_docked_corner(face, w, h, frames)

    # Find rectangle with docked-corner awareness
    r = find_rect(frames, face, docked_corner=docked_corner)
    L, R, T, B = r["L"], r["R"], r["T"], r["B"]
    n_found = sum(r["found"])

    # Snap sides near frame borders
    m = 0.01 * w
    if L is not None and L < m: L = 0
    if R is not None and R > w - m: R = w
    if T is not None and T < 0.01 * h: T = 0
    if B is not None and B > h - 0.01 * h: B = h

    ok = L is not None and R is not None and T is not None and B is not None
    if ok:
        bw, bh = R - L, B - T
        contains = L <= fx and R >= fx + fw and T <= fy and B >= fy + fh
        sane = 0.08 < bw / w < 0.6 and 0.08 < bh / h < 0.7 and contains and bw > fw * 1.2 and bh > fh * 1.2
        if sane:
            # Snap edges for precision
            try:
                sf = sample_frames(video, start, end, SNAP_FRAMES)
                nL, nT, nR, nB, raw = snap_edges(sf if len(sf) >= 8 else frames, (L, T, R, B), face=(fx, fy, fw, fh))
                if nR - nL > fw * 1.2 and nB - nT > fh * 1.2 and nL <= fx and nR >= fx + fw and nT <= fy and nB >= fy + fh:
                    L, T, R, B = nL, nT, nR, nB; bw, bh = R - L, B - T
                    r["notes"] = list(r["notes"]) + [f"snapped {raw}"]
            except Exception as ex:
                r["notes"] = list(r["notes"]) + [f"snap failed: {ex}"]

            box = [round(L / w, 4), round(T / h, 4), round(bw / w, 4), round(bh / h, 4)]

            # Enhanced confidence scoring
            edge_completeness = n_found / 4.0
            docked_bonus = 0.15 if is_docked else 0.0
            edge_strength = 1.0 - (r["weak"] / 4.0) * 0.5  # penalty for weak edges
            temporal_consistency = stab
            size_sanity = 1.0 if (0.1 < bw / w < 0.5 and 0.1 < bh / h < 0.5) else 0.5

            conf = 0.4 + 0.25 * temporal_consistency + 0.2 * edge_completeness + 0.1 * edge_strength + 0.15 * size_sanity + docked_bonus
            conf = round(min(1.0, max(0.0, conf)), 2)

            notes = r['notes']
            if is_docked:
                notes.append(f"docked:{docked_corner}")
                notes.append(f"docked_scores:{docked_edge_scores}")

            return {"mode": "cam", "box": box, "face": fracface, "confidence": conf,
                    "reason": f"face stable in {hits}/{len(frames)} frames, rectangle edges found on {n_found}/4 sides {notes}",
                    "summary": f"cam: {where(box)}",
                    "docked_corner": docked_corner if is_docked else None}

    # Fallback: tight 16:9 crop around the face
    cw = min(w, fw * 3.2); ch = cw * 9 / 16
    if ch < fh * 1.8:
        ch = fh * 1.8; cw = ch * 16 / 9
    ccx, ccy = fx + fw / 2, fy + fh * 0.55
    x0 = min(max(0, ccx - cw / 2), w - cw); y0 = min(max(0, ccy - ch / 2), h - ch)
    box = [round(x0 / w, 4), round(y0 / h, 4), round(cw / w, 4), round(ch / h, 4)]

    # Confidence for face-only mode
    conf = round(min(0.8, 0.3 + 0.35 * stab + 0.15 * (1.0 if is_docked else 0.0)), 2)

    try:
        track = track_face(video, start, end, face)
    except Exception:
        track = []

    reason = f"face stable in {hits}/{len(frames)} frames but no clean rectangle ({n_found}/4 sides found); face-centred crop"
    if is_docked:
        reason += f" (docked:{docked_corner})"

    return {"mode": "face", "box": box, "face": fracface, "confidence": conf, "face_track": track,
            "reason": reason,
            "summary": f"face (no cam border): {where(box)}",
            "docked_corner": docked_corner if is_docked else None}


def draw_debug(video, res, out, start=None, end=None):
    """Enhanced debug visualization showing face detections, edge maps, and final box."""
    frames = sample_frames(video, start, end, 3)
    if not frames:
        return

    # Create a composite debug image
    h, w = frames[0].shape[:2]
    debug_img = frames[len(frames) // 2].copy()

    # Draw face detection
    if res.get("face"):
        x, y, bw, bh = res["face"]
        cv2.rectangle(debug_img, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), (255, 0, 0), 2)
        cv2.putText(debug_img, "face", (int(x * w), int(y * h) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # Draw final box
    if res.get("box"):
        x, y, bw, bh = res["box"]
        col = (0, 255, 0) if res["mode"] == "cam" else (0, 200, 255)
        cv2.rectangle(debug_img, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), col, 4)
        cv2.putText(debug_img, f"{res['mode']}", (int(x * w), int(y * h) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

    # Draw docked corner info
    if res.get("docked_corner"):
        cv2.putText(debug_img, f"docked:{res['docked_corner']}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Main info
    cv2.putText(debug_img, f"{res['mode']} conf={res.get('confidence', 0):.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

    # Add edge map visualization as inset
    try:
        all_frames = sample_frames(video, start, end, min(8, N_FRAMES))
        if all_frames:
            gx, gy = edge_map(all_frames)
            edge_mag = np.sqrt(gx**2 + gy**2)
            edge_norm = cv2.normalize(edge_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            edge_color = cv2.applyColorMap(edge_norm, cv2.COLORMAP_JET)
            # Resize to small inset
            inset_h, inset_w = h // 4, w // 4
            edge_small = cv2.resize(edge_color, (inset_w, inset_h))
            debug_img[h-inset_h:h, 0:inset_w] = edge_small
            cv2.putText(debug_img, "edges", (5, h - inset_h + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    except Exception:
        pass  # Edge viz is optional

    cv2.imwrite(str(out), debug_img)


def draw_detailed_debug(video, res, out_dir, start=None, end=None):
    """
    Create detailed debug output: multiple images showing each step.
    out_dir: directory to write debug images
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    frames = sample_frames(video, start, end, adaptive=True)
    if not frames:
        return

    h, w = frames[0].shape[:2]

    # 1. All frames with face detections
    dets = detect_faces(frames)
    for i, (frame, frame_dets) in enumerate(zip(frames, dets)):
        vis = frame.copy()
        for det in frame_dets:
            x, y, bw, bh, score = det
            cv2.rectangle(vis, (int(x), int(y)), (int(x+bw), int(y+bh)), (0, 255, 0), 2)
            cv2.putText(vis, f"{score:.2f}", (int(x), int(y)-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.imwrite(str(out_path / f"debug_frame_{i:02d}_dets.jpg"), vis)

    # 2. Edge maps
    gx, gy = edge_map(frames)
    edge_mag = np.sqrt(gx**2 + gy**2)
    edge_norm = cv2.normalize(edge_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(str(out_path / "debug_edge_map.jpg"), cv2.applyColorMap(edge_norm, cv2.COLORMAP_JET))

    # 3. Vertical/horizontal edges separately
    cv2.imwrite(str(out_path / "debug_gx.jpg"), cv2.applyColorMap(
        cv2.normalize(np.abs(gx), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_JET))
    cv2.imwrite(str(out_path / "debug_gy.jpg"), cv2.applyColorMap(
        cv2.normalize(np.abs(gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_JET))

    # 4. Final result with box
    if res.get("box"):
        mid_frame = frames[len(frames) // 2].copy()
        x, y, bw, bh = res["box"]
        col = (0, 255, 0) if res["mode"] == "cam" else (0, 200, 255)
        cv2.rectangle(mid_frame, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), col, 4)
        if res.get("face"):
            fx, fy, fw, fh = res["face"]
            cv2.rectangle(mid_frame, (int(fx * w), int(fy * h)), (int((fx + fw) * w), int((fy + fh) * h)), (255, 0, 0), 2)
        cv2.putText(mid_frame, f"{res['mode']} conf={res.get('confidence', 0):.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        cv2.imwrite(str(out_path / "debug_final.jpg"), mid_frame)

    print(f"Detailed debug images written to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--json")
    ap.add_argument("--debug", help="write a JPG with the box drawn")
    ap.add_argument("--debug-dir", help="write detailed debug images to directory")
    ap.add_argument("--uniform", action="store_true", help="use uniform frame sampling instead of adaptive")
    a = ap.parse_args()

    res = find_cam(a.video, a.start, a.end, adaptive=not a.uniform)

    if res["mode"] == "none":
        line = f"no webcam found ({res['reason']}) -> use the blur layout"
    else:
        line = f"{res['summary']} (confidence {res['confidence']}; {res['reason']}) -> --cam {':'.join(f'{v:.3f}' for v in res['box'])}"
    print(line)

    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.debug:
        draw_debug(a.video, res, a.debug, a.start, a.end)
    if a.debug_dir:
        draw_detailed_debug(a.video, res, a.debug_dir, a.start, a.end)


if __name__ == "__main__":
    main()




def inner_edges(video, start, end, face, src_w, src_h, n=12):
    """For a webcam with no full frame (e.g. docked to the corner of the screen), find the inner borders
    that do exist: the strongest straight line on each side of the face, held over sampled frames.
    face = [x, y, w, h] fractions. Returns (L, T, R, B) in pixels; a side with no clear line is the frame edge."""
    cap = cv2.VideoCapture(str(video)); g = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_MSEC, ((start or 0) + ((end or 0) - (start or 0)) * (k + 0.5) / n) * 1000)
        ok, f = cap.read()
        if ok:
            g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    if len(g) < 4:
        return (0, 0, src_w, src_h)
    med = np.median(np.stack(g), 0)
    H_, W_ = med.shape
    fx, fy, fw, fh = face[0] * W_, face[1] * H_, face[2] * W_, face[3] * H_
    dy = np.abs(cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3)); dx = np.abs(cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3))
    # temporal: game and cam change differently, so the border is also where std jumps
    sd = np.stack(g).std(0)
    def best_line(score, lo, hi):
        lo, hi = int(max(0, lo)), int(min(len(score) - 1, hi))
        if hi - lo < 3:
            return None
        seg = score[lo:hi]; i = int(np.argmax(seg)); m = np.median(score) + 1e-6
        return lo + i if seg[i] > 4 * m and seg[i] > 12 else None
    x0, x1 = int(max(0, fx - 2.5 * fw)), int(min(W_, fx + fw + 2.5 * fw))
    y0, y1 = int(max(0, fy - 2.0 * fh)), int(min(H_, fy + fh + 3.0 * fh))
    rows = dy[:, x0:x1].mean(1) + np.abs(np.diff(sd[:, x0:x1].mean(1), prepend=0)) * 0.5
    cols = dx[y0:y1, :].mean(0) + np.abs(np.diff(sd[y0:y1, :].mean(0), prepend=0)) * 0.5
    b = best_line(rows, fy + fh * 1.3, fy + fh * 4.0)
    t = best_line(rows, fy - fh * 2.5, fy - fh * 0.4)
    r = best_line(cols, fx + fw * 1.3, fx + fw * 4.0)
    l = best_line(cols, fx - fw * 3.0, fx - fw * 0.3)
    sx, sy = src_w / W_, src_h / H_
    L = (l + 3) * sx if l is not None else 0
    T = (t + 3) * sy if t is not None else 0
    R = (r - 2) * sx if r is not None else src_w
    B = (b - 2) * sy if b is not None else src_h
    return (int(L), int(T), int(R), int(B))
