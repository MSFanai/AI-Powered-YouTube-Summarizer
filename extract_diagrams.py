# extract_diagrams.py
import os
import logging
import shutil
import warnings
import cv2
import numpy as np
from PIL import Image
from filter_frames import diagram_quality, dedupe_images, frame_order
from visual_selector import select_visuals

def sample_frames(video_path, out_dir="frames_raw", interval_seconds=3):
    """
    Save sampled frames every interval_seconds.
    """
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * interval_seconds)))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open video for diagram extraction.")
    frame_num = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_num % step == 0:
            path = os.path.join(out_dir, f"frame_{frame_num}.jpg")
            cv2.imwrite(path, frame)
            saved += 1
        frame_num += 1
    cap.release()
    return out_dir

def detect_and_crop_diagram_regions(frame_path, min_contour_area_fraction=0.05, margin=10):
    """
    Given a frame image path, find rectangular-ish large contours
    and return a list of cropped PIL images (as file paths if saved).
    """
    img = cv2.imread(frame_path)
    if img is None:
        return []
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Blur and adaptive threshold to get shapes/text regions
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    th = cv2.adaptiveThreshold(blur, 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 11, 2)

    # Morphology to connect text blocks or shapes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9,9))
    morph = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crops = []
    min_area = h * w * min_contour_area_fraction

    for cnt in contours:
        x,y,ww,hh = cv2.boundingRect(cnt)
        area = ww * hh
        # Filter by area & aspect ratio
        if area < min_area:
            continue
        ar = ww / float(hh)
        # keep both roughly rectangular and wide rectangles (slides)
        if ar < 0.3 or ar > 5:
            continue
        # apply margin and clip to image
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(w, x + ww + margin)
        y1 = min(h, y + hh + margin)
        crop = img[y0:y1, x0:x1]
        if diagram_quality(crop):
            crops.append(crop)

    # Prefer real full-frame content over arbitrary center crops when no
    # meaningful region is found. Preserve the diagram's context.
    if not crops and diagram_quality(img):
        crops.append(img)
    # convert crops (np arrays) into saved files and return paths
    saved_paths = []
    for i, c in enumerate(crops):
        pil = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        parent = os.path.dirname(frame_path)
        crop_dir = os.path.join(os.path.dirname(parent), os.path.basename(parent) + "_cropped")
        out_path = os.path.join(crop_dir, f"{os.path.splitext(os.path.basename(frame_path))[0]}_crop{i}.jpg")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        pil.save(out_path)
        saved_paths.append(out_path)
    return saved_paths

def extract_diagrams_from_video(video_path,
                                tmp_frames_dir="frames_raw",
                                out_dir="frames",
                                interval_seconds=3):
    """
    High-level function:
    - sample frames
    - detect & crop diagram regions per sampled frame
    - dedupe cropped images
    - save final crops in out_dir and return list of paths
    """
    vision_enabled = bool(os.getenv("OPENAI_API_KEY")) and os.getenv("DIAGRAM_VISION","1") != "0"
    sampling_interval = min(interval_seconds, 1.5) if vision_enabled else interval_seconds
    sample_frames(video_path, out_dir=tmp_frames_dir, interval_seconds=sampling_interval)
    raw_paths = [os.path.join(tmp_frames_dir,f) for f in
                 sorted(os.listdir(tmp_frames_dir),key=frame_order)
                 if f.lower().endswith(".jpg")]
    safe_out = os.path.abspath(out_dir)
    os.makedirs(safe_out, exist_ok=True)
    # Drop only practically identical adjacent frames before visual screening.
    candidates = []
    previous = None
    for path in raw_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        tiny = cv2.resize(img,(160,90),interpolation=cv2.INTER_AREA)
        if previous is not None and np.mean(cv2.absdiff(tiny,previous)) < 0.5:
            continue
        candidates.append(path)
        previous = tiny
    # Same model and API key as the original summarizer. No new dependency.
    if candidates and vision_enabled:
        vision_dir = os.path.join(tmp_frames_dir,"semantic_crops")
        try:
            chosen = select_visuals(candidates,vision_dir)
            final = []
            # Semantic selection already distinguishes meaningful annotations.
            # Remove exact pixel duplicates only at this stage.
            import hashlib
            seen = set()
            for path in sorted(chosen,key=frame_order):
                with open(path,"rb") as handle:
                    digest=hashlib.sha256(handle.read()).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                dest=os.path.join(safe_out,os.path.basename(path))
                shutil.copy2(path,dest)
                final.append(dest)
            return final
        except Exception as exc:
            logging.getLogger(__name__).warning("Visual screening failed (%s); using local diagram filter.",type(exc).__name__)
            warnings.warn("Semantic diagram screening failed; local filtering was used.",RuntimeWarning)
    # Offline fallback: prefer complete regions; never use small fragmented crops.
    all_crops = []
    for frame_path in candidates:
        img = cv2.imread(frame_path)
        if img is None:
            continue
        crops = detect_and_crop_diagram_regions(frame_path, min_contour_area_fraction=.16, margin=18)
        large = []
        for path in crops:
            crop = cv2.imread(path)
            if crop is not None and crop.shape[0]*crop.shape[1]>=.24*img.shape[0]*img.shape[1]:
                large.append(path)
        if large:
            all_crops.append(max(large,key=lambda p: cv2.imread(p).shape[0]*cv2.imread(p).shape[1]))
        elif diagram_quality(img):
            all_crops.append(frame_path)
    final_paths=[]
    for path in dedupe_images(all_crops):
        dest=os.path.join(safe_out,os.path.basename(path))
        shutil.copy2(path,dest)
        final_paths.append(dest)
    return final_paths
