import eyeposition as ep
import noselength as nl
import eyeangle as ea

import cv2
import numpy as np

def calc_distance(nose_length, nose_length_pixels, focal_length):
    # Calculate the distance from the camera to the user's face
    # using the known nose length and the measured nose length in pixels
    distance = (nose_length * focal_length) / nose_length_pixels
    return distance

nose_length = 0
while True:
    x = input("Nose length in centimeters:")
    try:
        x = float(x);
        nose_length = x
        break
    except:
        print("Wrong input, please use a number.")
#40 -> 60 -> 17
vid = cv2.VideoCapture("testvideos/nosetest2.mp4")  # opens your webcam (0 = first camera)

fails = 0
nose_length_pixels =0 
while (True):
    
    config = ep.config_read('config.txt')
    ret, frame = vid.read()
    if not ret:
        print("Failed to grab frame")
        break

    nose_length_pixels_try = nl.get_nose_length(frame)
    color = (0, 255, 0) 
    if nose_length_pixels_try is not None:
        nose_length_pixels = nose_length_pixels_try
        cv2.putText(frame, f"nose length: {nose_length_pixels:.2f} pixels", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1,color, 2)
    else:
        color = (0, 0, 255)
        fails += 1

    focal_length = float(config.get('focal length', 0))
    distance = calc_distance(nose_length, nose_length_pixels, focal_length)
    cv2.putText(frame, f"Distance: {distance:.2f} cm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,color, 2)
    cv2.imshow('Frame', frame)
    
    key = cv2.waitKey(10) & 0xFF
    if key == ord('q'):
        break

print(f"Fails: {fails}")

