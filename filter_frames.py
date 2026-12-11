"""Conservative diagram quality scoring and near-duplicate filtering."""
import os
import re
import cv2
import numpy as np
from skimage.metrics import structural_similarity

def frame_order(path):
    match = re.search(r"frame_(\d+)", os.path.basename(path))
    return (int(match.group(1)) if match else 0, os.path.basename(path))

def diagram_quality(img):
    """Return a structural quality score, or zero for weak candidates."""
    if img is None or img.size == 0:
        return 0.0
    h, w = img.shape[:2]
    if min(h, w) < 80 or not 0.3 <= w / h <= 5:
        return 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 640 / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if gray.std() < 12 or cv2.Laplacian(gray, cv2.CV_64F).var() < 18:
        return 0.0
    edges = cv2.Canny(gray, 65, 160)
    density = np.count_nonzero(edges) / edges.size
    if not 0.012 <= density <= 0.40:
        return 0.0
    tiles = [tile for row in np.array_split(edges, 4, axis=0)
             for tile in np.array_split(row, 4, axis=1)]
    coverage = sum(np.count_nonzero(t) / t.size > 0.008 for t in tiles) / len(tiles)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=24,
                            minLineLength=max(12, min(gray.shape)//12), maxLineGap=7)
    count = 0 if lines is None else len(lines)
    # Reject isolated edges, smooth clothing and weak contours.
    if coverage < 0.25 or count < 4:
        return 0.0
    return float(coverage * min(count, 100) * min(density, 0.15))

def _descriptor(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (256, 192), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].flatten()[1:]
    phash = dct > np.median(dct)
    edges = cv2.Canny(small, 65, 160)
    orb = cv2.ORB_create(nfeatures=900)
    feature_image = cv2.resize(gray, (512, 384), interpolation=cv2.INTER_AREA)
    kp, des = orb.detectAndCompute(feature_image, None)
    return small, phash, edges, img.shape[1] / img.shape[0], kp, des

def _near_duplicate(a, b, threshold=8):
    ga, ha, ea, ra, ka, da = a
    gb, hb, eb, rb, kb, db = b
    if max(ra, rb) / min(ra, rb) > 1.18:
        return False
    distance = np.count_nonzero(ha != hb)
    score = structural_similarity(ga, gb, data_range=255)
    # Require agreement on actual marks rather than blank slide backgrounds.
    dil_a = cv2.dilate(ea, np.ones((3,3), np.uint8))
    dil_b = cv2.dilate(eb, np.ones((3,3), np.uint8))
    missing_a = np.count_nonzero((ea > 0) & (dil_b == 0)) / max(1, np.count_nonzero(ea))
    missing_b = np.count_nonzero((eb > 0) & (dil_a == 0)) / max(1, np.count_nonzero(eb))
    if max(missing_a, missing_b) < 0.12 and (score >= 0.95 or (distance <= threshold and score >= 0.84)):
        return True
    # Compare spatial tiles to tolerate a moving presenter over a static board.
    # Require agreement in informative regions, not just empty background.
    informative = matched = 0
    for y in range(0, 192, 48):
        for x in range(0, 256, 64):
            a1, b1 = ga[y:y+48, x:x+64], gb[y:y+48, x:x+64]
            e1, e2 = ea[y:y+48, x:x+64], eb[y:y+48, x:x+64]
            if max(np.mean(e1 > 0), np.mean(e2 > 0)) < 0.025:
                continue
            informative += 1
            if structural_similarity(a1, b1, data_range=255) >= 0.88:
                matched += 1
    if informative >= 5 and matched >= 5 and matched / informative >= 0.70:
        return True
    if da is None or db is None or min(len(da), len(db)) < 20:
        return False
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .72*p[1].distance]
    if len(good) < 25:
        return False
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if matrix is None or mask is None:
        return False
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 25 or inliers.mean() < .75:
        return False
    # Require features across the content, not just a shared title/logo.
    pts = src[inliers]
    spread = np.ptp(pts, axis=0)
    return bool(spread[0] > 230 and spread[1] > 160 and
                matched >= 4 and matched / max(1, informative) >= .55 and
                min(missing_a, missing_b) < .22)

def dedupe_images(image_paths, phash_threshold=8):
    """Keep the highest-scoring representative of each near-duplicate group."""
    groups = []
    for path in sorted(image_paths, key=frame_order):
        img = cv2.imread(path)
        quality = diagram_quality(img)
        if not quality:
            continue
        desc = _descriptor(img)
        matched = next((i for i, (_, _, d) in enumerate(groups)
                        if _near_duplicate(desc, d, phash_threshold)), None)
        if matched is None:
            groups.append((path, quality, desc))
        elif quality > groups[matched][1]:
            groups[matched] = (path, quality, desc)
    return sorted([p for p, _, _ in groups], key=frame_order)

def filter_unique_frames(folder="frames", threshold=8):
    import shutil
    output = "unique_frames"
    os.makedirs(output, exist_ok=True)
    paths = [os.path.join(folder, f) for f in os.listdir(folder)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    for path in dedupe_images(paths, threshold):
        shutil.copy2(path, os.path.join(output, os.path.basename(path)))
    return output

if __name__ == "__main__":
    print("Unique frames in:", filter_unique_frames())
