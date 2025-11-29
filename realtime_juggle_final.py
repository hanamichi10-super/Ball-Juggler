import cv2
import numpy as np
import mediapipe as mp
import time
from playsound import playsound

# =============================
# MEDIAPIPE FOOT TRACKING
# =============================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# =============================
# STATE
# =============================
juggles = 0
last_juggle_time = 0

ball_y_hist = []
foot_y_hist = []

# =============================
# COLOR RANGE FOR YOUR BALL
# (Based on your real webcam image)
# =============================

# Cream panels (appear greenish-yellow in webcam)
lower_cream = np.array([15, 30, 80])
upper_cream = np.array([35, 160, 255])

# Blue panels (appear dark-blue / black-ish)
lower_blue = np.array([95, 40, 20])
upper_blue = np.array([130, 255, 150])

# Remove skin (to avoid foot confusion)
lower_skin = np.array([0, 20, 70])
upper_skin = np.array([15, 150, 255])


def detect_ball(frame):
    """Uses combined HSV mask + Hough circle detection."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Color masks
    mask_cream = cv2.inRange(hsv, lower_cream, upper_cream)
    mask_blue  = cv2.inRange(hsv, lower_blue, upper_blue)
    mask = cv2.bitwise_or(mask_cream, mask_blue)

    # Remove skin
    mask_skin = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(mask_skin))

    # Clean noise
    mask = cv2.medianBlur(mask, 7)

    # Find connected components
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0

    for c in contours:
        area = cv2.contourArea(c)
        if 300 < area < 20000:
            x,y,w,h = cv2.boundingRect(c)
            ratio = w / float(h)
            if 0.6 < ratio < 1.4:
                if area > best_area:
                    best_area = area
                    cx = x + w//2
                    cy = y + h//2
                    best = (x,y,x+w,y+h,cx,cy)

    # ALSO try Hough circle detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=80,
        param1=80,
        param2=30,
        minRadius=20,
        maxRadius=120
    )

    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (cx, cy, r) in circles:
            # If circle matches detected color blob → HIGH CONFIDENCE BALL
            if best:
                bx1,by1,bx2,by2,_,_ = best
                if bx1 < cx < bx2 and by1 < cy < by2:
                    return best
            else:
                return (cx-r, cy-r, cx+r, cy+r, cx, cy)

    return best


def detect_feet(frame, results):
    """Returns highest foot Y."""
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
print("Camera started.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ----- FEET -----
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    foot_y = detect_feet(frame, results)
    if foot_y:
        foot_y_hist.append(foot_y)
        foot_y_hist = foot_y_hist[-6:]
        cv2.circle(frame, (50, foot_y), 8, (255,0,0), -1)

    # ----- BALL -----
    ball = detect_ball(frame)
    if ball:
        x1,y1,x2,y2,cx,cy = ball

        ball_y_hist.append(cy)
        ball_y_hist = ball_y_hist[-6:]

        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),3)
        cv2.circle(frame,(cx,cy),6,(0,255,255),-1)

    # ----- JUGGLE LOGIC -----
    if ball and foot_y and len(ball_y_hist)>=5 and len(foot_y_hist)>=5:
        ball_up = upward_motion(ball_y_hist)
        foot_up = upward_motion(foot_y_hist)
        close = abs(ball_y_hist[-1] - foot_y_hist[-1]) < 160

        if ball_up and foot_up and close:
            if time.time() - last_juggle_time > 0.35:
                juggles += 1
                last_juggle_time = time.time()
                print("JUGGLE:", juggles)
                try:
                    playsound("ding.wav")
                except:
                    pass

    # HUD display
    cv2.putText(frame, f"Juggles: {juggles}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255),3)

    cv2.imshow("FINAL BALL + FOOT JUGGLER", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
 