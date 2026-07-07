import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2

from config.settings import LANDMARK_VISIBILITY
from config.settings import MIN_DETECTION_CONFIDENCE
from config.settings import MIN_PRESENCE_CONFIDENCE
from config.settings import MIN_TRACKING_CONFIDENCE
from config.settings import MODEL_PATH

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

POSE_CONNECTIONS = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
)


class HandRaiseDetector:

    def __init__(
            self,
            margin,
            draw_landmarks=True,
            visibility_threshold=LANDMARK_VISIBILITY,
            model_path=MODEL_PATH):
        if not model_path.exists():
            raise RuntimeError(
                f"Model pose tidak ditemukan: {model_path}. "
                "Pastikan file models/pose_landmarker_lite.task tersedia."
            )

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe belum terinstall. Jalankan: pip install -r requirements.txt"
            ) from exc

        self.margin = margin
        self.draw_landmarks = draw_landmarks
        self.visibility_threshold = visibility_threshold
        self.mp = mp
        self.last_timestamp_ms = 0

        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_pose_presence_confidence=MIN_PRESENCE_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            output_segmentation_masks=False
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        mp_image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=rgb
        )
        result = self.landmarker.detect_for_video(
            mp_image,
            self._next_timestamp_ms()
        )

        return self._is_hand_raised(result), result

    def draw(self, frame, result):
        if not self.draw_landmarks or not result.pose_landmarks:
            return

        landmarks = result.pose_landmarks[0]
        height, width = frame.shape[:2]

        for start, end in POSE_CONNECTIONS:
            if self._visible(landmarks[start]) and self._visible(landmarks[end]):
                cv2.line(
                    frame,
                    self._point(landmarks[start], width, height),
                    self._point(landmarks[end], width, height),
                    (0, 255, 0),
                    2
                )

        for landmark in landmarks:
            if self._visible(landmark):
                cv2.circle(
                    frame,
                    self._point(landmark, width, height),
                    4,
                    (0, 255, 255),
                    -1
                )

    def close(self):
        self.landmarker.close()

    def _next_timestamp_ms(self):
        timestamp_ms = int(time.perf_counter() * 1000)

        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1

        self.last_timestamp_ms = timestamp_ms
        return timestamp_ms

    def _is_hand_raised(self, result):
        if not result.pose_landmarks:
            return False

        landmarks = result.pose_landmarks[0]

        return (
            self._side_raised(landmarks, LEFT_WRIST, LEFT_SHOULDER)
            or self._side_raised(landmarks, RIGHT_WRIST, RIGHT_SHOULDER)
        )

    def _side_raised(self, landmarks, wrist_id, shoulder_id):
        wrist = landmarks[wrist_id]
        shoulder = landmarks[shoulder_id]

        if not self._visible(wrist) or not self._visible(shoulder):
            return False

        return wrist.y < shoulder.y - self.margin

    def _visible(self, landmark):
        return landmark.visibility >= self.visibility_threshold

    def _point(self, landmark, width, height):
        x = int(max(0.0, min(1.0, landmark.x)) * width)
        y = int(max(0.0, min(1.0, landmark.y)) * height)

        return x, y
