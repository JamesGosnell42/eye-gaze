import eyeposition as ep
import noselength as nl
import eyeangle as ea

import cv2
import numpy as np


nose_length = 0
while True:
    x = input("Nose length in centimeters:")
    try:
        x = float(x);
        nose_length = x
        break
    except:
        print("Wrong input, please use a number.")


vid = cv2.VideoCapture(0)  # opens your webcam (0 = first camera)


while (True):
    
    config = ep.config_read('config.txt')
    ret, frame = vid.read()
    if not ret:
        print("Failed to grab frame")
        break
    nose_length_pixels = nl.get_nose_length(frame)
    eye_angles = ea.get_eye_angles(frame)
    eye_center = ea.get_eye_center(frame)

    look_x, look_y = ep.calculate_look_position(config, nose_length, nose_length_pixels, eye_angles, eye_center)

    #translate look_x and look_y to screen coordinates from centameters to pixels
    screen_height = float(config.get('Screen Height', 0))
    screen_length = float(config.get('Screen Length', 0))
    screen_height_pixels = frame.shape[0]
    screen_length_pixels = frame.shape[1]
    look_x_pixels = (look_x / screen_length) * screen_length_pixels
    look_y_pixels = (look_y / screen_height) * screen_height_pixels
    if look_x_pixels > 0 and look_x_pixels < screen_length_pixels and look_y_pixels > 0 and look_y_pixels < screen_height_pixels:
        cv2.circle(frame, center=(int(look_x_pixels), int(look_y_pixels)), radius=50, color=(0, 255, 0), thickness=2)
    cv2.imshow('Frame', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

