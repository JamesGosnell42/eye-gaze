import eyeposition as ep
import noselength as nl
import eyeangle as ea

import cv2
import numpy as np

def calc_distance(nose_length, nose_length_pixels, focal_length):
    # Calculate the distance from the camera to the user's face
    # using the known nose length and the measured nose length in pixels
    focal_length = 500  # This is an example value; you may need to calibrate this for your camera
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

ft = 1
inch = 2
DEFAULT_VIDEO = 'setup_videos/' +str(ft)+'ft'+str(inch)+'in.mp4'
vid = cv2.VideoCapture(DEFAULT_VIDEO)  # opens your webcam (0 = first camera)


while (True):
    
    config = ep.config_read('config.txt')
    ret, frame = vid.read()
    if not ret:
        print("Failed to grab frame")
        break
    nose_length_pixels = nl.get_nose_length(frame)
    config = nl.config_read('config.txt')
    focal_length = float(config.get('focal length', 0))
    distance = calc_distance(nose_length, nose_length_pixels, focal_length)
    cv2.putText(frame, f"Distance: {distance:.2f} cm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Frame', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

