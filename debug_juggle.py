print("Starting script...")

import cv2
print("OpenCV imported OK.")

from ultralytics import YOLO
print("YOLO imported OK.")

cap = cv2.VideoCapture(0)
print("Camera opened:", cap.isOpened())

ret, frame = cap.read()
print("Frame read:", ret)

cap.release()
print("Done.")
