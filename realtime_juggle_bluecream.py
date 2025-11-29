import cv2
import numpy as np
import mediapipe as mp
import time
from playsound import playsound

# =======================
# MEDIAPIPE SETUP
# =======================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# =======================
# STATE
# =======================
juggles = 0
last_juggle_time = 0

ball_y_hist = []
foot_y_hist = []

# =======================
# COLOR RANGES FOR YOUR BALL
# =======================
# Cream (yellowish)
lower_cream = np.array([10, 30, 120])
upper_cream = np.array([30, 140, 255])

# Blue
lower_blue = np.array([95, 80, 40])
upper_blue = np.array([130, 255, 255])

# Skin mask (to remove feet from ball mask)
lower_skin = np.array([0, 30, 60])
upper_skin = np.array([20, 150, 255])


def detect_ball(frame):
    """Detects your Adidas ball using combined color regions + shape."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Ball colors
    mask_cream = cv2.inRange(hsv, lower_cream, upper_cream)
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # Combine
    mask_ball = cv2.bitwise_or(mask_cream, mask_blue)

    # Remove skin tones (feet)
    mask_skin = cv2.inRange(hsv, lower_skin, upper_skin)
    mask_ball = cv2.bitwise_and(mask_ball, cv2.bitwise_not(mask_skin))

    # Clean mask
    mask = cv2.medianBlur(mask_ball, 7)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0

    for c in contours:
        area = cv2.contourArea(c)
        if 300 < area < 10000:
            x,y,w,h = cv2.boundingRect(c)
            ratio = w / float(h)
            if 0.6 < ratio < 1.4:
                if area > best_area:
                    best_area = area
                    cx = x + w//2
                    cy = y + h//2
                    best = (x,y,x+w,y+h,cx,cy)

    return best



def detect_feet(frame, results):
    """Returns lowest foot Y position."""
    h,w,_ = frame.shape
    if not results.pose_landmarks:
        return None

    lm = results.pose_landmarks.landmark
    left = int(lm[mp_pose.PoseLandmark.LEFT_ANKLE].y * h)
    right = int(lm[mp_pose.PoseLandmark.RIGHT_ANKLE].y * h)

    return min(left, right)



def upward_motion(hist):
    if len(hist) < 5:
        return False
    return hist[-3] > hist[-2] < hist[-1]



cap = cv2.VideoCapture(0)
print("Camera OK. Starting...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h,w,_ = frame.shape

    # ---- Detect feet ----
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    foot_y = detect_feet(frame, results)
    if foot_y:
        foot_y_hist.append(foot_y)
        if len(foot_y_hist) > 6:
            foot_y_hist = foot_y_hist[-6:]

        cv2.circle(frame, (30, foot_y), 8, (255,0,0), -1)

    # ---- Detect ball ----
    ball = detect_ball(frame)
    if ball:
        x1,y1,x2,y2,cx,cy = ball
        ball_y_hist.append(cy)
        if len(ball_y_hist) > 6:
            ball_y_hist = ball_y_hist[-6:]

        # Draw square
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),3)
        cv2.circle(frame,(cx,cy),6,(0,255,255),-1)

    # ---- Juggle detection ----
    if ball and foot_y and len(ball_y_hist)>=5 and len(foot_y_hist)>=5:
        ball_up = upward_motion(ball_y_hist)
        foot_up = upward_motion(foot_y_hist)

        close = abs(ball_y_hist[-1] - foot_y_hist[-1]) < 140

        if ball_up and foot_up and close:
            if time.time() - last_juggle_time > 0.35:
                juggles += 1
                last_juggle_time = time.time()
                print("JUGGLE:", juggles)
                try:
                    playsound("ding.wav")
                except:
                    pass

    # HUD
    cv2.putText(frame, f"Juggles: {juggles}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255),3)

    cv2.imshow("Blue/Cream Ball Juggle Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
