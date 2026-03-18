# Smart Behavioral Video Compression

## Overview

This project implements an intelligent video compression system designed for CCTV footage. The objective is to significantly reduce storage requirements while preserving frames that contain meaningful human activity. The system removes redundant frames such as static scenes and near-duplicates, ensuring efficient storage without losing critical information.

---

## Approach

The solution follows the required pipeline:

### 1. Perceptual Hashing (pHash)

Each frame is converted to grayscale and resized. A Discrete Cosine Transform (DCT) is applied, and a hash is generated. Frames with similarity greater than 95% compared to the last kept frame are discarded as near-duplicates.

### 2. Motion Estimation

Motion between consecutive frames is estimated using an optical-flow-inspired approach. Frames with motion below a defined threshold are considered static and discarded.

### 3. Face Detection

A Haar Cascade classifier is used to detect faces. Frames containing faces are always preserved, regardless of motion, to ensure that human presence is not lost.

### 4. Context Preservation

To maintain temporal continuity, at least one frame is retained every three seconds, even in low-motion segments.

### 5. Video Re-encoding

The selected frames are re-encoded into an H.264 MP4 video using FFmpeg at a fixed frame rate.

---

## Optimizations

To improve performance while maintaining correctness:

* Frames are resized before processing to reduce computational load
* Frame sampling is applied to avoid processing every frame
* Face detection is performed selectively instead of on every frame
* Motion estimation parameters are tuned for faster execution

---

## Results

The system achieves substantial compression while preserving important content:

* Significant reduction in file size (greater than 70 percent)
* Preservation of frames containing human activity
* Effective removal of static and duplicate frames

Example:

* Original duration: approximately 120 seconds
* Compressed duration: approximately 10 seconds
* Size reduction: greater than 90 percent

---

## Output Files

* `solution.py` — Main implementation
* `compressed_output.mp4` — Compressed video output
* `compression_report.html` — Visual report with thumbnails and statistics
* `segments_kept.json` — Structured metadata of retained segments
* `demo.mp4` — Demonstration of execution

---

## Technology Stack

* Python 3.9+
* OpenCV
* NumPy
* FFmpeg

---

## Execution

Run the following command:

```bash
python solution.py
```

Ensure that FFmpeg is installed and accessible in the system path.

---

## Notes

* The implementation adheres to the required pipeline and constraints
* The solution is designed to work offline without external dependencies
* Performance optimizations were applied to balance speed and accuracy

---

## Conclusion

This system demonstrates an effective approach to intelligent video compression by combining perceptual hashing, motion estimation, and face detection. It achieves high compression ratios while preserving semantically important content, making it suitable for real-world surveillance applications.
