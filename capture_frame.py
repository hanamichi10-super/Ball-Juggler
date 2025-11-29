import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Press S to Save Frame", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        cv2.imwrite("webcam_frame.jpg", frame)
        print("Saved as webcam_frame.jpg")
        break
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
