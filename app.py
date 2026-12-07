import math
import time
import threading
import io
import wave
import base64
from collections import deque
from pathlib import Path

import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Driver Drowsiness & Yawning Detection",
    page_icon="🚗",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "face_landmarker.task",
    BASE_DIR / "face_landmarker.task",
]

# ============================================================
# DETECTION CONFIGURATION (retained from the desktop project)
# ============================================================
EAR_THRESHOLD = 0.21
CLOSED_EYE_DURATION = 1.50

MAR_THRESHOLD = 0.62
YAWN_DURATION = 0.80

SMOOTHING_WINDOW = 5

ENABLE_HEAD_POSE_WARNING = True
HEAD_TILT_WARNING_DEGREES = 25.0
SHOW_LANDMARKS = True


def make_alarm_wav(frequency=1100, duration=0.28, sample_rate=22050):
    """Create a short browser-playable beep (no OS audio device required)."""
    samples = (np.sin(2 * np.pi * frequency * np.arange(
        int(sample_rate * duration)
    ) / sample_rate) * 0.35 * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


ALARM_BEEP = make_alarm_wav()
ALARM_BEEP_B64 = base64.b64encode(ALARM_BEEP).decode("ascii")

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

MOUTH_LEFT = 61
MOUTH_RIGHT = 291
MOUTH_TOP = 13
MOUTH_BOTTOM = 14


def calculate_ear(eye_points):
    vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
    vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
    horizontal = np.linalg.norm(eye_points[0] - eye_points[3])
    if horizontal < 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def calculate_mar(landmarks):
    left = np.array([landmarks[MOUTH_LEFT].x, landmarks[MOUTH_LEFT].y])
    right = np.array([landmarks[MOUTH_RIGHT].x, landmarks[MOUTH_RIGHT].y])
    top = np.array([landmarks[MOUTH_TOP].x, landmarks[MOUTH_TOP].y])
    bottom = np.array([landmarks[MOUTH_BOTTOM].x, landmarks[MOUTH_BOTTOM].y])

    mouth_width = np.linalg.norm(right - left)
    mouth_opening = np.linalg.norm(bottom - top)
    if mouth_width < 1e-6:
        return 0.0
    return mouth_opening / mouth_width


def calculate_head_tilt(landmarks, width, height):
    left_eye = np.array([landmarks[263].x * width, landmarks[263].y * height])
    right_eye = np.array([landmarks[33].x * width, landmarks[33].y * height])
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = np.degrees(np.arctan2(dy, dx))
    return abs(float(angle))


def draw_status_panel(frame, avg_ear, mar, status, fps_value,
                      blink_count, yawn_count):
    lines = [
        f"EAR: {avg_ear:.3f}",
        f"MAR: {mar:.3f}",
        f"Yawns: {yawn_count}",
        f"Blinks: {blink_count}",
        f"FPS: {fps_value:.1f}",
        status,
    ]
    for index, line in enumerate(lines):
        y = 42 + index * 30
        color = (0, 255, 255) if index == 5 else (255, 255, 255)
        cv2.putText(
            frame, line, (25, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, 2, cv2.LINE_AA
        )


def draw_alert(frame, title, subtitle):
    height, width, _ = frame.shape
    cv2.rectangle(frame, (0, height - 125), (width, height), (0, 0, 160), -1)
    cv2.putText(
        frame, title, (30, height - 75), cv2.FONT_HERSHEY_SIMPLEX,
        1.0, (255, 255, 255), 3, cv2.LINE_AA
    )
    cv2.putText(
        frame, subtitle, (30, height - 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2, cv2.LINE_AA
    )


class DrowsinessProcessor(VideoProcessorBase):
    """Runs MediaPipe and the original EAR/MAR logic on each browser video frame."""

    def __init__(self):
        self.lock = threading.Lock()
        self.face_landmarker = None
        self.model_error = None

        self.eye_closed_start = None
        self.yawn_start = None
        self.ear_history = deque(maxlen=SMOOTHING_WINDOW)
        self.mar_history = deque(maxlen=SMOOTHING_WINDOW)

        self.drowsiness_alert = False
        self.yawn_alert = False
        self.head_warning = False
        self.eyes_were_closed = False
        self.yawn_was_active = False

        self.blink_count = 0
        self.yawn_count = 0
        self.alert_count = 0

        self.previous_timestamp = -1
        self.fps_start = time.monotonic()
        self.fps_frames = 0
        self.fps = 0.0

        self.avg_ear = 0.0
        self.mar = 0.0
        self.head_tilt = 0.0
        self.status = "Waiting for camera..."
        self.alert_active = False
        self.face_detected = False

        model_path = next((p for p in MODEL_CANDIDATES if p.is_file()), None)
        if model_path is None:
            self.model_error = (
                "Model file not found. Put face_landmarker.task inside "
                "the models/ folder beside app.py."
            )
            return

        try:
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(model_path)
                ),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_faces=1,
            )
            self.face_landmarker = (
                mp.tasks.vision.FaceLandmarker.create_from_options(options)
            )
        except Exception as exc:
            self.model_error = f"Could not load MediaPipe model: {exc}"

    def _smooth(self, values, new_value):
        values.append(float(new_value))
        return float(np.mean(values))

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        height, width = image.shape[:2]

        if self.model_error:
            cv2.putText(
                image, "MODEL ERROR", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
            )
            cv2.putText(
                image, self.model_error[:90], (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2
            )
            return av.VideoFrame.from_ndarray(image, format="bgr24")

        if self.face_landmarker is None:
            return av.VideoFrame.from_ndarray(image, format="bgr24")

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        timestamp_ms = max(
            int(time.monotonic() * 1000),
            self.previous_timestamp + 1
        )
        self.previous_timestamp = timestamp_ms

        try:
            results = self.face_landmarker.detect_for_video(
                mp_image, timestamp_ms
            )
        except Exception as exc:
            cv2.putText(
                image, f"Detection error: {str(exc)[:65]}",
                (15, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 255), 2
            )
            return av.VideoFrame.from_ndarray(image, format="bgr24")

        self.drowsiness_alert = False
        self.yawn_alert = False
        self.head_warning = False
        self.face_detected = bool(results.face_landmarks)

        if results.face_landmarks:
            landmarks = results.face_landmarks[0]

            right_eye_points = np.array(
                [[landmarks[i].x * width, landmarks[i].y * height]
                 for i in RIGHT_EYE],
                dtype=np.float32
            )
            left_eye_points = np.array(
                [[landmarks[i].x * width, landmarks[i].y * height]
                 for i in LEFT_EYE],
                dtype=np.float32
            )

            right_ear = calculate_ear(right_eye_points)
            left_ear = calculate_ear(left_eye_points)
            raw_ear = (right_ear + left_ear) / 2.0
            self.avg_ear = self._smooth(self.ear_history, raw_ear)

            raw_mar = calculate_mar(landmarks)
            self.mar = self._smooth(self.mar_history, raw_mar)

            if SHOW_LANDMARKS:
                for index in RIGHT_EYE + LEFT_EYE:
                    x = int(landmarks[index].x * width)
                    y = int(landmarks[index].y * height)
                    cv2.circle(image, (x, y), 2, (0, 255, 0), -1)

                for index in [
                    MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, MOUTH_BOTTOM
                ]:
                    x = int(landmarks[index].x * width)
                    y = int(landmarks[index].y * height)
                    cv2.circle(image, (x, y), 3, (255, 0, 255), -1)

            current_time = time.monotonic()

            # Eye closure and blink counting
            if self.avg_ear < EAR_THRESHOLD:
                if self.eye_closed_start is None:
                    self.eye_closed_start = current_time
                closed_duration = current_time - self.eye_closed_start

                cv2.putText(
                    image, f"Eyes closed: {closed_duration:.1f}s",
                    (20, 245), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (0, 255, 255), 2
                )
                if closed_duration >= CLOSED_EYE_DURATION:
                    self.drowsiness_alert = True
                self.eyes_were_closed = True
            else:
                if self.eyes_were_closed:
                    self.blink_count += 1
                self.eyes_were_closed = False
                self.eye_closed_start = None

            # Yawn detection and counting
            if self.mar >= MAR_THRESHOLD:
                if self.yawn_start is None:
                    self.yawn_start = current_time
                yawn_duration = current_time - self.yawn_start

                cv2.putText(
                    image, f"Yawn duration: {yawn_duration:.1f}s",
                    (20, 275), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 0, 255), 2
                )
                if yawn_duration >= YAWN_DURATION:
                    self.yawn_alert = True
                self.yawn_was_active = True
            else:
                if self.yawn_was_active:
                    self.yawn_count += 1
                self.yawn_was_active = False
                self.yawn_start = None

            # Supplementary head tilt warning
            self.head_tilt = calculate_head_tilt(landmarks, width, height)
            if (
                ENABLE_HEAD_POSE_WARNING
                and self.head_tilt >= HEAD_TILT_WARNING_DEGREES
            ):
                self.head_warning = True

            # Final alert decision (same priority as the original project)
            if self.drowsiness_alert and self.yawn_alert:
                self.status = "CRITICAL: EYES CLOSED + YAWNING"
                draw_alert(
                    image, "DROWSINESS ALERT!",
                    "Eyes closed and prolonged yawning detected"
                )
            elif self.drowsiness_alert:
                self.status = "DROWSINESS DETECTED"
                draw_alert(
                    image, "DROWSINESS ALERT!",
                    "Eyes have remained closed too long"
                )
            elif self.yawn_alert:
                self.status = "YAWNING DETECTED"
                draw_alert(
                    image, "YAWNING ALERT!",
                    "Take a break - prolonged yawn detected"
                )
            elif self.head_warning:
                self.status = "HEAD TILT WARNING"
                cv2.putText(
                    image, "HEAD TILT WARNING", (20, height - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2
                )
            elif self.avg_ear < EAR_THRESHOLD:
                self.status = "Eyes closing..."
            elif self.mar >= MAR_THRESHOLD:
                self.status = "Mouth opening..."
            else:
                self.status = "Driver OK"

            self.alert_active = (
                self.drowsiness_alert or self.yawn_alert
            )
            if self.alert_active:
                self.alert_count += 1

            self.fps_frames += 1
            elapsed = time.monotonic() - self.fps_start
            if elapsed >= 1.0:
                self.fps = self.fps_frames / elapsed
                self.fps_frames = 0
                self.fps_start = time.monotonic()

            draw_status_panel(
                image, self.avg_ear, self.mar, self.status,
                self.fps, self.blink_count, self.yawn_count
            )

        else:
            self.eye_closed_start = None
            self.yawn_start = None
            self.eyes_were_closed = False
            self.yawn_was_active = False
            self.alert_active = False
            self.status = "NO FACE DETECTED"
            cv2.putText(
                image, "NO FACE DETECTED", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2
            )
            cv2.putText(
                image, "Please look toward the camera", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2
            )

        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def snapshot(self):
        with self.lock:
            return {
                "status": self.status,
                "ear": self.avg_ear,
                "mar": self.mar,
                "blinks": self.blink_count,
                "yawns": self.yawn_count,
                "alerts": self.alert_count,
                "fps": self.fps,
                "head_tilt": self.head_tilt,
                "alert_active": self.alert_active,
                "face_detected": self.face_detected,
                "model_error": self.model_error,
            }

    def stop(self):
        if self.face_landmarker is not None:
            try:
                self.face_landmarker.close()
            except Exception:
                pass
            self.face_landmarker = None


# ============================================================
# STREAMLIT USER INTERFACE
# ============================================================
st.title("🚗 Driver Drowsiness & Yawning Detection")
st.caption(
    "Real-time face-landmark monitoring using EAR, MAR and head-tilt analysis."
)

with st.expander("How this system works", expanded=False):
    st.write(
        "- **Drowsiness:** detects prolonged eye closure using Eye Aspect Ratio (EAR).\n"
        "- **Yawning:** detects prolonged mouth opening using Mouth Aspect Ratio (MAR).\n"
        "- **Head tilt:** provides an additional roll-angle warning.\n"
        "- **Blink and yawn counters:** count completed eye closures and mouth-opening events."
    )

model_path = next((p for p in MODEL_CANDIDATES if p.is_file()), None)
if model_path is None:
    st.error(
        "The MediaPipe model file was not found. Create a `models` folder "
        "beside `app.py` and place `face_landmarker.task` inside it."
    )
    st.stop()

st.info(
    "Select START, then allow camera access in your browser. "
    "Use STOP when you finish."
)

ctx = webrtc_streamer(
    key="driver-drowsiness-stream",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=DrowsinessProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

st.subheader("Live monitoring")

status_slot = st.empty()
metrics_slot = st.empty()
details_slot = st.empty()
enable_audio_alerts = st.checkbox("Enable browser sound alerts", value=True)

# Streamlit fragment refreshes the dashboard without restarting the video processor.
@st.fragment(run_every="1s")
def show_live_metrics():
    processor = ctx.video_processor
    if processor is None:
        status_slot.info("Camera is not running. Press START to begin monitoring.")
        return

    data = processor.snapshot()

    if data["model_error"]:
        status_slot.error(data["model_error"])
        return

    if data["alert_active"]:
        status_slot.error(f"🚨 {data['status']}")
        if enable_audio_alerts:
            # Keep the browser audio element looping for the entire alert.
            # It is removed when the alert clears (for example, when the driver
            # opens their eyes after a prolonged-closure warning).
            alarm_html = f"""
                <audio autoplay loop>
                    <source src="data:audio/wav;base64,{ALARM_BEEP_B64}" type="audio/wav">
                </audio>
            """
            st.components.v1.html(alarm_html, height=1, scrolling=False)
    elif data["status"] == "NO FACE DETECTED":
        status_slot.warning(data["status"])
    elif data["status"] == "HEAD TILT WARNING":
        status_slot.warning(data["status"])
    else:
        status_slot.success(f"✅ {data['status']}")

    with metrics_slot.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Blink count", data["blinks"])
        c2.metric("Yawn count", data["yawns"])
        c3.metric("Alert frames", data["alerts"])
        c4.metric("FPS", f"{data['fps']:.1f}")

    with details_slot.container():
        c1, c2, c3 = st.columns(3)
        c1.metric("EAR", f"{data['ear']:.3f}")
        c2.metric("MAR", f"{data['mar']:.3f}")
        c3.metric("Head tilt", f"{data['head_tilt']:.1f}°")


show_live_metrics()

st.divider()
st.caption(
    "Safety note: This is an experimental assistance tool, not a certified "
    "vehicle safety device. It can produce false positives or miss signs of "
    "fatigue. Drivers must never rely on it as a substitute for rest or safe driving."
)
