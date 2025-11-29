import cv2
import numpy as np
from collections import deque
from playsound import playsound


def play_ding():
    """Play sound when a juggle is detected."""
    try:
        playsound("ding.wav")
    except Exception as e:
        print("Sound error:", e)


class SoccerBallJuggleCounter:
    def __init__(self):
        self.juggle_count = 0
        self.trajectory = deque(maxlen=20)
        self.last_height = None
        self.rising = False

    def detect_ball(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # White/black soccer ball detection
        lower_white = np.array([0, 0, 140])
        upper_white = np.array([180, 80, 255])
        mask = cv2.inRange(hsv, lower_white, upper_white)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 100 < area < 5000:  # adjust for your camera distance
                if area > best_area:
                    best = cnt
                    best_area = area

        if best is None:
            return None

        M = cv2.moments(best)
        if M["m00"] == 0:
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        return (cx, cy)

    def update_juggle_logic(self, y):
        if self.last_height is None:
            self.last_height = y
            return

        # Track if ball is rising or falling
        if y < self.last_height:
            self.rising = True
        elif y > self.last_height and self.rising:
            # Ball finished rising → juggle detected
            self.juggle_count += 1
            print(f"JUGGLE: {self.juggle_count}")
            play_ding()
            self.rising = False

        self.last_height = y


def main():
    print("starting program...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera failed")
        return

    print("camera open OK")

    counter = SoccerBallJuggleCounter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ball = counter.detect_ball(frame)

        if ball is not None:
            cx, cy = ball

            # Draw circle on ball
            cv2.circle(frame, (cx, cy), 15, (0, 255, 0), 3)

            # Trigger juggle detection
            counter.update_juggle_logic(cy)

        # Display counter
        cv2.putText(frame, f"Juggles: {counter.juggle_count}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Soccer Juggle Counter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
