import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from playsound import playsound
import time

# --------------------------
# LOAD YOLO MODEL
# --------------------------
model = YOLO("yolov8n.pt")

# Ball class index depends on YOLO version
BALL_CLASSES = [32, 0]  # 32=sports ball, 0=person (if misclassified)

# --------------------------
# MEDIAPIPE FOOT TRACKING
# --------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# --------------------------
# STATE VARIABLES
# --------------------------
juggles = 0
last_juggle_time = 0

ball_y_history = []
foot_y_history = []

def detect_ball_yolo(frame):
    """Runs YOLO and returns (x1,y1,x2,y2,center_x,center_y,confidence) for ball"""
    results = model(frame, verbose=False)

    best_ball = None
    best_conf = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls in BALL_CLASSES and conf > 0.35:  # confidence threshold
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Pick highest confidence ball
                if conf > best_conf:
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    best_conf = conf
                    best_ball = (x1, y1, x2, y2, cx, cy, conf)

    return best_ball


def detect_feet(frame):
    """Uses MediaPipe to detect left & right ankle Y positions."""
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if not results.pose_landmarks:
        return None

    lm = results.pose_landmarks.landmark

    left_y = int(lm[mp_pose.PoseLandmark.LEFT_ANKLE].y * h)
    right_y = int(lm[mp_pose.PoseLandmark.RIGHT_ANKLE].y * h)

    return min(left_y, right_y)  # whichever foot is higher


def is_upward_motion(history):
    """Returns True if there is a local upward movement."""
    if len(history) < 5:
        return False
    return history[-3] > history[-2] < history[-1]


# ================================
# MAIN CAMERA LOOP
# ================================
cap = cv2.VideoCapture(0)
print("Camera open OK")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # --------------------------
    # YOLO BALL DETECTION (Square)
    # --------------------------
    ball = detect_ball_yolo(frame)
    ball_y = None

    if ball:
        x1, y1, x2, y2, cx, cy, conf = ball
        ball_y = cy

        # Draw square box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.circle(frame, (cx, cy), 6, (0,255,255), -1)

        ball_y_history.append(ball_y)
        if len(ball_y_history) > 6:
            ball_y_history = ball_y_history[-6:]

    # --------------------------
    # FOOT DETECTION
    # --------------------------
    foot_y = detect_feet(frame)
    if foot_y:
        cv2.circle(frame, (50, foot_y), 8, (255,0,0), -1)
        foot_y_history.append(foot_y)
        if len(foot_y_history) > 6:
            foot_y_history = foot_y_history[-6:]

    # --------------------------
    # JUGGLE LOGIC
    # --------------------------
    if ball_y and foot_y and len(ball_y_history)>=5 and len(foot_y_history)>=5:

        ball_up = is_upward_motion(ball_y_history)
        foot_up = is_upward_motion(foot_y_history)

        # Ball must be close to the foot vertically
        vertical_close = abs(ball_y - foot_y) < 130

        if ball_up and foot_up and vertical_close:
            if time.time() - last_juggle_time > 0.35:  # debounce
                juggles += 1
                last_juggle_time = time.time()
                print(f"JUGGLE: {juggles}")
                try:
                    playsound("ding.wav")
                except:
                    print("ding sound error")

    # --------------------------
    # HUD Overlays
    # --------------------------
    cv2.putText(frame, f"Juggles: {juggles}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 3)

    cv2.imshow("Juggle Counter (YOLO + Feet)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
