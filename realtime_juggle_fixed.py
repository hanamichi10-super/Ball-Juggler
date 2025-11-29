import cv2
import numpy as np
import mediapipe as mp
from playsound import playsound
import time

# --------------------
# COLOR RANGE FOR YOUR BLUE/CREAM BALL
# --------------------
# Cream / beige
lower_cream = np.array([10, 20, 150])
upper_cream = np.array([30, 100, 255])

# Blue part
lower_blue = np.array([95, 80, 80])
upper_blue = np.array([130, 255, 255])

# --------------------
# MEDIAPIPE INIT
# --------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(enable_segmentation=False)

# --------------------
# STATE
# --------------------
last_juggle_time = 0
juggles = 0
ball_y_history = []
foot_y_history = []


def detect_ball(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, lower_cream, upper_cream)
    mask2 = cv2.inRange(hsv, lower_blue, upper_blue)
    mask = cv2.bitwise_or(mask1, mask2)

    mask = cv2.medianBlur(mask, 7)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0

    for c in contours:
        area = cv2.contourArea(c)
        if 200 < area < 5000:
            (x, y, w, h) = cv2.boundingRect(c)
            ratio = w / float(h)
            if 0.6 < ratio < 1.4:  # roughly circle
                if area > best_area:
                    best = (x + w//2, y + h//2, area)
                    best_area = area

    return best


def detect_feet(frame, results):
    h, w, _ = frame.shape
    if not results.pose_landmarks:
        return None, None

    lm = results.pose_landmarks.landmark

    left_ankle = lm[mp_pose.PoseLandmark.LEFT_ANKLE]
    right_ankle = lm[mp_pose.PoseLandmark.RIGHT_ANKLE]

    left_y = int(left_ankle.y * h)
    right_y = int(right_ankle.y * h)

    return left_y, right_y


# --------------------
# MAIN LOOP
# --------------------
cap = cv2.VideoCapture(0)
print("Camera opened.")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Feet detection
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    left_y, right_y = detect_feet(frame, results)

    if left_y and right_y:
        foot_y = min(left_y, right_y)
        foot_y_history.append(foot_y)
        if len(foot_y_history) > 5:
            foot_y_history = foot_y_history[-5:]

    # Ball detection
    ball = detect_ball(frame)
    if ball:
        bx, by, area = ball
        ball_y_history.append(by)
        if len(ball_y_history) > 5:
            ball_y_history = ball_y_history[-5:]

        cv2.circle(frame, (bx, by), 20, (0, 255, 0), 3)

    # -------------------------------------------
    # JUGGLE DETECTION
    # -------------------------------------------
    if len(ball_y_history) >= 5 and len(foot_y_history) >= 5:
        ball_up = ball_y_history[-3] > ball_y_history[-2] < ball_y_history[-1]
        foot_up = foot_y_history[-3] > foot_y_history[-2] < foot_y_history[-1]

        vertical_close = abs(ball_y_history[-1] - foot_y_history[-1]) < 120

        if ball_up and foot_up and vertical_close:
            if time.time() - last_juggle_time > 0.35:  # debounce
                juggles += 1
                last_juggle_time = time.time()
                print("JUGGLE:", juggles)
                playsound("ding.wav")

    # Display
    cv2.putText(frame, f"Juggles: {juggles}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 3)

    cv2.imshow("Juggle Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
