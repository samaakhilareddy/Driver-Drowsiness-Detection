
import cv2
import mediapipe as mp
import numpy as np
import time
import winsound
import threading

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

model_path = BASE_DIR / "models" / "face_landmarker.task"

EAR_THRESHOLD = 0.21

CLOSED_EYE_DURATION = 2.0

# Alarm control
alarm_active = False


# ==========================================
# 2. ALARM FUNCTION
# ==========================================

def play_alarm():

    global alarm_active

    while alarm_active:

        winsound.Beep(2500, 500)

        time.sleep(0.1)


def start_alarm():

    global alarm_active

    if not alarm_active:

        alarm_active = True

        threading.Thread(
            target=play_alarm,
            daemon=True
        ).start()


def stop_alarm():

    global alarm_active

    alarm_active = False


# ==========================================
# 3. MEDIAPIPE INITIALIZATION
# ==========================================

BaseOptions = mp.tasks.BaseOptions

FaceLandmarker = mp.tasks.vision.FaceLandmarker

FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

RunningMode = mp.tasks.vision.RunningMode


options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=str(model_path)
    ),

    running_mode=RunningMode.VIDEO,

    num_faces=1
)


face_landmarker = FaceLandmarker.create_from_options(options)

print("MediaPipe Model Loaded Successfully!")


# ==========================================
# 4. EYE LANDMARK INDICES
# ==========================================

RIGHT_EYE = [33, 160, 158, 133, 153, 144]

LEFT_EYE = [362, 385, 387, 263, 373, 380]


# ==========================================
# 5. EAR CALCULATION
# ==========================================

def calculate_ear(eye_points):

    vertical_1 = np.linalg.norm(
        eye_points[1] - eye_points[5]
    )

    vertical_2 = np.linalg.norm(
        eye_points[2] - eye_points[4]
    )

    horizontal = np.linalg.norm(
        eye_points[0] - eye_points[3]
    )

    if horizontal == 0:
        return 0.0

    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    return ear


# ==========================================
# 6. WEBCAM INITIALIZATION
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    face_landmarker.close()

    raise RuntimeError("Webcam not accessible")


# Eye closure timer
eye_closed_start = None

previous_timestamp = -1


# ==========================================
# 7. MAIN PROCESSING LOOP
# ==========================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = max(
            int(time.monotonic() * 1000),
            previous_timestamp + 1
        )

        previous_timestamp = timestamp_ms

        results = face_landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )


        # ==================================
        # 8. FACE DETECTION
        # ==================================

        if results.face_landmarks:

            landmarks = results.face_landmarks[0]

            right_eye_points = []

            left_eye_points = []


            # Extract right eye
            for index in RIGHT_EYE:

                landmark = landmarks[index]

                x = int(landmark.x * w)

                y = int(landmark.y * h)

                right_eye_points.append([x, y])

                cv2.circle(
                    frame,
                    (x, y),
                    3,
                    (0, 255, 0),
                    -1
                )


            # Extract left eye
            for index in LEFT_EYE:

                landmark = landmarks[index]

                x = int(landmark.x * w)

                y = int(landmark.y * h)

                left_eye_points.append([x, y])

                cv2.circle(
                    frame,
                    (x, y),
                    3,
                    (255, 0, 0),
                    -1
                )


            # Convert into NumPy arrays
            right_eye_points = np.array(right_eye_points)

            left_eye_points = np.array(left_eye_points)


            # ==================================
            # 9. CALCULATE EAR
            # ==================================

            right_ear = calculate_ear(right_eye_points)

            left_ear = calculate_ear(left_eye_points)

            avg_ear = (right_ear + left_ear) / 2.0


            # ==================================
            # 10. DROWSINESS DETECTION
            # ==================================

            current_time = time.monotonic()

            if avg_ear < EAR_THRESHOLD:

                if eye_closed_start is None:

                    eye_closed_start = current_time

                closed_duration = (
                    current_time - eye_closed_start
                )

                if closed_duration >= CLOSED_EYE_DURATION:

                    cv2.putText(
                        frame,
                        "DROWSINESS ALERT!",
                        (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3
                    )

                    start_alarm()

                else:

                    cv2.putText(
                        frame,
                        "Eyes Closing...",
                        (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )

            else:

                eye_closed_start = None

                stop_alarm()


            # ==================================
            # 11. DISPLAY INFORMATION
            # ==================================

            cv2.putText(
                frame,
                f"Right EAR: {right_ear:.3f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Left EAR: {left_ear:.3f}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Average EAR: {avg_ear:.3f}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        else:

            # Stop alarm if face is lost
            eye_closed_start = None

            stop_alarm()

            cv2.putText(
                frame,
                "No Face Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )


        # ==================================
        # 12. DISPLAY OUTPUT
        # ==================================

        cv2.imshow(
            "Driver Drowsiness Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


finally:

    stop_alarm()

    cap.release()

    face_landmarker.close()

    cv2.destroyAllWindows()

    print("Application Closed Successfully!")
