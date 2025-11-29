import cv2
import numpy as np
from collections import deque
from playsound import playsound
import threading

# ---- PLAY SOUND WITHOUT LAG ----
def beep():
    threading.Thread(target=lambda: playsound("ding.wav"), daemon=True).start()

class JuggleTracker:
    def __init__(self):
        self.trajectory = deque(maxlen=20)
        self.juggles = 0
        self.last_direction = None
        self.min_peak_diff = 12  # tune if needed

    def detect_ball(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # ---- BLUE RANGE (your ball) ----
        lower_blue = np.array([90, 60, 30])
        upper_blue = np.array([130, 255, 255])

        # ---- BEIGE RANGE (your ball) ----
        lower_beige = np.array([10, 20, 120])
        upper_beige = np.array([30, 140, 255])

        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
        mask_beige = cv2.inRange(hsv, lower_beige, upper_beige)

        mask = cv2.bitwise_or(mask_blue, mask_beige)

        # Clean noise
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Largest contour = ball
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if area < 150:   # ignore tiny objects
            return None

        M = cv2.moments(c)
        if M["m00"] == 0:
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        return (cx, cy), c

    def update(self, ball_y):
        self.trajectory.append(ball_y)

        if len(self.trajectory) < 5:
            return

        # Check direction
        if self.trajectory[-1] > self.trajectory[-2]:
            direction = "down"
        else:
            direction = "up"

        # Detect peak (y goes from down → up)
        if self.last_direction == "down" and direction == "up":
            if abs(self.trajectory[-3] - self.trajectory[-1]) > self.min_peak_diff:
                self.juggles += 1
                print(f"JUGGLE: {self.juggles}")
                beep()

        self.last_direction = direction


def main():
    tracker = JuggleTracker()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera not found")
        return

    print("Camera open — start juggling!")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = tracker.detect_ball(frame)
        if result:
            (cx, cy), contour = result

            # Draw ball
            cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)
            cv2.drawContours(frame, [contour], -1, (255, 0, 0), 2)

            tracker.update(cy)

        # Show juggle count
        cv2.putText(frame, f"Juggles: {tracker.juggles}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

        cv2.imshow("Juggle Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
