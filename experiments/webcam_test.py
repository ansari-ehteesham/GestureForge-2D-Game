"""
From this file we'll first test the webcame of the laptop or desktop
"""

import cv2

camera = cv2.VideoCapture(0)

while True:
    success, frame = camera.read()
    if not success:
        print("Failed to Capture")
        break
    
    cv2.imshow("GestureForge AI", frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    
camera.release()
cv2.destroyAllWindows()