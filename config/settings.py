"""
Konfigurasi aplikasi webcam hand-blur.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MIRROR_PREVIEW = True
WINDOW_NAME = "AI Hand Blur Camera"

# Blur
BLUR_KERNEL = 81

# Pose detection
MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
HAND_RAISE_MARGIN = 0.04
MIN_DETECTION_CONFIDENCE = 0.6
MIN_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.6
LANDMARK_VISIBILITY = 0.5
DRAW_LANDMARKS = True
