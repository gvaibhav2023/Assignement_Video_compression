"""
video_compression.py
Sentio Mind · Project 2 · Smart Behavioral Video Compression

Copy this file to solution.py and fill in every TODO block.
Do not rename any function.
Run: python solution.py
Requires ffmpeg installed on your system: sudo apt install ffmpeg
"""

import cv2
import json
import base64
import subprocess
import time
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
VIDEO_IN               = Path("video_sample_1.mov")
VIDEO_OUT              = Path("compressed_output.mp4")
REPORT_HTML_OUT        = Path("compression_report.html")
SEGMENTS_JSON_OUT      = Path("segments_kept.json")

PHASH_THRESHOLD        = 0.95   # similarity above this = near-duplicate, discard
MOTION_KEEP_THRESH     = 0.28   # keep frame if motion exceeds this (no face needed)
MOTION_DISCARD_THRESH  = 0.15   # definitely discard below this
CONTEXT_EVERY_SEC      = 3      # force-keep one frame every this many seconds
OUTPUT_FPS             = 37     # frame rate of the output video
OUTPUT_CRF             = 32     # ffmpeg quality: lower = better quality + larger file


# ---------------------------------------------------------------------------
# PERCEPTUAL HASH
# ---------------------------------------------------------------------------

def compute_phash(frame: np.ndarray) -> str:
    """
    Compute a perceptual hash of the frame.
    Steps: resize to 32×32 grayscale → DCT → threshold at mean → flatten to bit string.
    Return a string of '0' and '1' characters, length 64.

    You can use the imagehash library (imagehash.phash) or implement manually.
    TODO: implement
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (16, 16))
    resized = np.float32(resized)

    dct = cv2.dct(resized)
    dct_low = dct[:8, :8]

    mean = np.mean(dct_low)
    hash_bits = dct_low > mean

    return ''.join(['1' if x else '0' for x in hash_bits.flatten()])


def phash_similarity(h1: str, h2: str) -> float:
    """
    Compare two hash strings. Return 1.0 if identical, 0.0 if completely different.
    Formula: 1.0 - (hamming_distance / length)
    """
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0

    # count positions where bits differ
    hamming_distance = sum(c1 != c2 for c1, c2 in zip(h1, h2))

    # convert to similarity
    similarity = 1.0 - (hamming_distance / len(h1))

    return similarity


# ---------------------------------------------------------------------------
# MOTION SCORE
# ---------------------------------------------------------------------------

def compute_motion_score(prev_gray, curr_gray: np.ndarray) -> float:
    """
    Dense optical flow between two grayscale frames. Return mean magnitude, ~0.0-1.0.
    If prev_gray is None, return 0.0.
    TODO: cv2.calcOpticalFlowFarneback
    Params: pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2
    """
    if prev_gray is None:
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        0.5, 2, 9, 2, 3, 1.0,0
    )

    # convert flow vectors to magnitude
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    # return average motion
    return float(np.mean(magnitude))


# ---------------------------------------------------------------------------
# FACE PRESENCE CHECK
# ---------------------------------------------------------------------------

def has_face(frame: np.ndarray, cascade) -> bool:
    """
    True if at least one face detected. Use the Haar cascade passed in.
    Equalise histogram on grayscale first for better CCTV detection.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Improve contrast (important for CCTV-like videos)
    gray = cv2.equalizeHist(gray)

    # Detect faces
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(20, 20)
    )

    # Return True if any face detected
    return len(faces) > 0

# ---------------------------------------------------------------------------
# FRAME KEEP DECISION
# ---------------------------------------------------------------------------

def should_keep_frame(frame: np.ndarray,
                      prev_frame,
                      prev_kept_hash: str,
                      last_kept_time_sec: float,
                      current_time_sec: float,
                      cascade) -> tuple:

    # Convert current frame to gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # -------------------------------
    # Step 1: Duplicate check (pHash)
    # -------------------------------
    current_hash = compute_phash(frame)
    if prev_kept_hash:
        sim = phash_similarity(current_hash, prev_kept_hash)
        if sim > PHASH_THRESHOLD:
            return False, "discarded_duplicate", 0.0, False

    # -------------------------------
    # Step 2: Motion score
    # -------------------------------
    prev_gray = None
    if prev_frame is not None:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    motion = compute_motion_score(prev_gray, gray)

    # -------------------------------
    # Step 3: Face detection
    # -------------------------------
    face = False
    if frame_idx % 20 == 0:
        face = has_face(frame, cascade)

    # -------------------------------
    # Step 4: Face override
    # -------------------------------
    if face and motion > MOTION_KEEP_THRESH:
        return True, "face_and_motion", motion, True

    if face:
        return True, "face_detected", motion, True

    # -------------------------------
    # Step 5: Motion rule
    # -------------------------------
    if motion > MOTION_KEEP_THRESH:
        return True, "motion_above_threshold", motion, False

    # -------------------------------
    # Step 6: Context rule (every 3 sec)
    # -------------------------------
    if (current_time_sec - last_kept_time_sec) >= CONTEXT_EVERY_SEC:
        return True, "context_frame", motion, False

    # -------------------------------
    # Step 7: Discard static frames
    # -------------------------------
    if motion < MOTION_DISCARD_THRESH:
        return False, "discarded_static", motion, False

    return False, "discarded_static", motion, False
# ---------------------------------------------------------------------------
# THUMBNAIL HELPER
# ---------------------------------------------------------------------------

def frame_to_b64_thumb(frame: np.ndarray, width: int = 200) -> str:
    """Resize frame keeping aspect ratio, encode as base64 JPEG."""
    h, w = frame.shape[:2]
    nh = int(h * width / w)
    thumb = cv2.resize(frame, (width, nh), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.b64encode(buf).decode("utf-8")


# ---------------------------------------------------------------------------
# VIDEO WRITING
# ---------------------------------------------------------------------------

def write_frames_to_video(kept_frames: list, output_path: Path,
                          fps: float, frame_size: tuple):
    """
    Write kept_frames to a temporary file, then re-encode with ffmpeg to H.264 MP4.

    Steps:
      1. Write to temp_raw.avi using cv2.VideoWriter (mp4v codec)
      2. Call ffmpeg: ffmpeg -y -i temp_raw.avi -vcodec libx264 -crf CRF -preset fast out.mp4
      3. Delete temp_raw.avi

    TODO: implement
    """
    temp_path = "temp_raw.avi"

    # Step 1: write raw video using OpenCV
    out = cv2.VideoWriter(
        temp_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        frame_size
    )

    for frame in kept_frames:
        out.write(frame)

    out.release()

    # Step 2: compress using ffmpeg (H.264)
    subprocess.run(
    f'"C:\\ffmpeg\\ffmpeg-8.1-essentials_build\\bin\\ffmpeg.exe" -y -i "{temp_path}" -vcodec libx264 -crf {OUTPUT_CRF} -preset fast "{output_path}"',
    shell=True
)

    # Step 3: delete temp file
    Path(temp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# HTML REPORT
# ---------------------------------------------------------------------------

def generate_compression_report(segments: list, stats: dict, output_path: Path):
    """
    Write a self-contained HTML file showing:
      - Original vs compressed size (MB and % reduction)
      - Original vs compressed duration (seconds)
      - Processing time
      - Storyboard grid: one thumbnail per segment
      - Frames kept vs discarded count

    No CDN. Inline CSS only. Must work offline.
    TODO: implement
    """
    html = f"""
    <html>
    <head>
    <title>Compression Report</title>
    <style>
    body {{ font-family: Arial; padding: 20px; }}
    h1 {{ color: #333; }}
    .grid {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    .card {{ border: 1px solid #ccc; padding: 10px; width: 220px; }}
    img {{ width: 100%; }}
    </style>
    </head>
    <body>

    <h1>Video Compression Report</h1>

    <h2>Stats</h2>
    <p><b>Original Size:</b> {stats['original_size_mb']} MB</p>
    <p><b>Compressed Size:</b> {stats['compressed_size_mb']} MB</p>
    <p><b>Reduction:</b> {stats['reduction_pct']}%</p>

    <p><b>Original Duration:</b> {stats['original_duration_sec']} sec</p>
    <p><b>Compressed Duration:</b> {stats['compressed_duration_sec']} sec</p>

    <p><b>Processing Time:</b> {stats['processing_time_sec']} sec</p>

    <p><b>Frames:</b> {stats['frames_kept']} kept / {stats['frames_original']} total</p>

    <h2>Storyboard</h2>

    <div class="grid">
    """

    for seg in segments:
        html += f"""
        <div class="card">
            <img src="data:image/jpeg;base64,{seg['thumbnail_b64']}" />
            <p><b>Segment {seg['segment_id']}</b></p>
            <p>{seg['start_sec']}s - {seg['end_sec']}s</p>
            <p>Reason: {seg['reason_kept']}</p>
        </div>
        """

    html += """
    </div>

    </body>
    </html>
    """

    with open(output_path, "w") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t_start = time.time()

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap          = cv2.VideoCapture(str(VIDEO_IN))
    total        = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in       = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fw           = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh           = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration     = total / fps_in
    orig_mb      = VIDEO_IN.stat().st_size / 1_000_000

    print(f"Input: {VIDEO_IN}  |  {total} frames  |  {duration:.1f}s  |  {orig_mb:.1f} MB")

    kept_frames = []
    segments    = []
    prev_frame  = None
    prev_hash   = ""
    last_kept_t = -999.0
    cur_seg     = None
    disc_dup    = 0
    disc_stat   = 0

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 🔥 Balanced frame skipping
        if frame_idx % 8 != 0:
            frame_idx += 1
            continue

        ts = frame_idx / fps_in

        # 🔥 Resize for processing
        frame_small = cv2.resize(frame, (320, 240))

        keep, reason, motion, face = should_keep_frame(
            frame_small, prev_frame, prev_hash, last_kept_t, ts, cascade
        )

        if keep:
            kept_frames.append(frame.copy())

            # 🔥 IMPORTANT FIX (consistent hashing)
            prev_hash = compute_phash(frame_small)

            last_kept_t = ts

            if cur_seg is None or (ts - cur_seg["end_sec"]) > 1.5:
                if cur_seg:
                    segments.append(cur_seg)

                cur_seg = {
                    "segment_id":            len(segments) + 1,
                    "start_sec":             round(ts, 2),
                    "end_sec":               round(ts, 2),
                    "frames_in_segment":     1,
                    "reason_kept":           reason,
                    "face_count_in_segment": 1 if face else 0,
                    "motion_score_avg":      round(motion, 3),
                    "thumbnail_b64":         frame_to_b64_thumb(frame),
                }
            else:
                cur_seg["end_sec"]                = round(ts, 2)
                cur_seg["frames_in_segment"]     += 1
                cur_seg["face_count_in_segment"] += 1 if face else 0

        else:
            if "duplicate" in reason:
                disc_dup += 1
            else:
                disc_stat += 1

        prev_frame = frame_small
        frame_idx += 1

    if cur_seg:
        segments.append(cur_seg)

    cap.release()

    print(f"Kept {len(kept_frames)} / {total} frames across {len(segments)} segments")
    print("Writing compressed video ...")

    write_frames_to_video(kept_frames, VIDEO_OUT, OUTPUT_FPS, (fw, fh))

    comp_mb = VIDEO_OUT.stat().st_size / 1_000_000 if VIDEO_OUT.exists() else 0.0
    t_end   = time.time()

    stats = {
        "source_video":             str(VIDEO_IN),
        "compressed_video":         str(VIDEO_OUT),
        "original_size_mb":         round(orig_mb, 2),
        "compressed_size_mb":       round(comp_mb, 2),
        "reduction_pct":            round((1 - comp_mb / (orig_mb + 1e-9)) * 100, 1),
        "original_duration_sec":    round(duration, 2),
        "compressed_duration_sec":  round(len(kept_frames) / OUTPUT_FPS, 2),
        "original_fps":             round(fps_in, 2),
        "output_fps":               OUTPUT_FPS,
        "frames_original":          total,
        "frames_kept":              len(kept_frames),
        "processing_time_sec":      round(t_end - t_start, 2),
        "segments":                 segments,
        "frames_discarded_reasons": {
            "near_duplicate_phash": disc_dup,
            "low_motion_no_face":   disc_stat,
            "total_discarded":      total - len(kept_frames),
        },
    }

    with open(SEGMENTS_JSON_OUT, "w") as f:
        json.dump(stats, f, indent=2)

    generate_compression_report(segments, stats, REPORT_HTML_OUT)

    print()
    print("=" * 55)
    print(f"  Done in {stats['processing_time_sec']}s")
    print(f"  Size:     {orig_mb:.1f} MB  →  {comp_mb:.1f} MB  ({stats['reduction_pct']}% smaller)")
    print(f"  Duration: {duration:.1f}s  →  {stats['compressed_duration_sec']:.1f}s")
    print(f"  Report  → {REPORT_HTML_OUT}")
    print(f"  JSON    → {SEGMENTS_JSON_OUT}")
    print("=" * 55)