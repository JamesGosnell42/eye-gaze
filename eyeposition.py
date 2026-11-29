
import math


def config_read(filename):
    """
    Reads the configuration file and returns a dictionary of settings.
    """
    config = {}
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                key, value = line.split(':', 1)
                config[key.strip()] = value.strip()
    return config

def calculate_look_position(config, dist_marker_length, dist_marker_pixels, eye_angles, eye_center):
    """
    Calculates the eye position based on the configuration settings.
    """
    # Example calculation using config values
    focal_length= float(config.get('focal length', 0))
    camera_Height = float(config.get('Camera Height', 0))

    #where in the frame the eye is located
    eye_x, eye_y = eye_center
    eye_y = camera_Height + eye_y  # Adjust for camera height
    #make x and y from pixels to centimeters
    eye_x = eye_x * (dist_marker_length / dist_marker_pixels)
    eye_y = eye_y * (dist_marker_length / dist_marker_pixels)


    #angle of gaze in degrees
    angle_x, angle_y = eye_angles
    

    # Calculate the distance of the eye in 3D space
    distance_to_screen = focal_length * (dist_marker_length / dist_marker_pixels)

    # Calculate where they eyes are looking on the screen based on the angles and distance
    look_x = eye_x + distance_to_screen * math.tan(math.radians(angle_x))
    look_y = eye_y + distance_to_screen * math.tan(math.radians(angle_y))
    

    return look_x, look_y