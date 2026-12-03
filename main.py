"""Webcam gaze tracker: shows where on the screen the user is looking.

Keys (in either window): c = calibrate (look straight into the camera lens for about a
second), r = reset the calibration, f = full-screen gaze view, q = quit.
"""

import math

import cv2
import numpy as np

import eyeangle as ea
import eyeposition as ep
import noselength as nl

CONFIG_FILE = "config.txt"
VIDEO_SOURCE = "testvideos/directiontest.mp4"        # 0 = first webcam, 
SMOOTHING = 0.3           # 0-1: lower is steadier, higher reacts faster
HOLD_FRAMES = 10          # keep the last dot this many frames when the eyes are lost (blinks)
CALIBRATION_FRAMES = 30   # frames averaged when calibrating
VIEW_WIDTH = 960          # pixel width of the gaze window
MARGIN_CM = 10.0          # space shown around the screen, so off-screen looks are visible


def ask_nose_length():
    while True:
        try:
            value = float(input("Nose length in centimeters: "))
        except ValueError:
            print("Wrong input, please use a number.")
            continue
        if value > 0:
            return value
        print("The nose length has to be more than 0.")


def draw_screen_view(size, px_per_cm, screen_cm, lens_cm, look_cm, note):
    """The screen as a gray rectangle with a margin around it, the camera, and the gaze point.
    All positions are in cm from the screen's top-left corner."""
    width, height = size
    view = np.full((height, width, 3), 25, np.uint8)

    def to_px(x_cm, y_cm):
        return (int(round((x_cm + MARGIN_CM) * px_per_cm)),
                int(round((y_cm + MARGIN_CM) * px_per_cm)))

    cv2.rectangle(view, to_px(0, 0), to_px(*screen_cm), (70, 70, 70), -1)      # the screen
    cv2.rectangle(view, to_px(0, 0), to_px(*screen_cm), (200, 200, 200), 2)    # its edge
    cv2.circle(view, to_px(*lens_cm), 6, (200, 200, 200), -1)                  # the camera
    if look_cm is not None:
        x, y = to_px(*look_cm)
        on_screen = 0 <= look_cm[0] <= screen_cm[0] and 0 <= look_cm[1] <= screen_cm[1]
        if 0 <= x < width and 0 <= y < height:
            # green on the screen, orange off the screen but inside the margin
            cv2.circle(view, (x, y), 25, (0, 255, 0) if on_screen else (0, 165, 255), 3)
        else:
            # beyond the margin: red dot at the window edge, in the direction of the look
            edge = (int(np.clip(x, 12, width - 13)), int(np.clip(y, 12, height - 13)))
            cv2.circle(view, edge, 10, (0, 0, 255), -1)
    if note:
        cv2.putText(view, note, (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return view


def main():
    nose_cm = ask_nose_length()
    config = ep.config_read(CONFIG_FILE)            # read once, not every frame
    screen_w = ep.setting(config, "screen length")
    screen_h = ep.setting(config, "screen height")
    lens_x = ep.setting(config, "camera offset x", screen_w / 2)
    ep.setting(config, "focal length")              # stop now, not mid-loop, if it's missing
    lens_y = -ep.setting(config, "camera height", 0.0)     # the lens sits above the top edge
    px_per_cm = VIEW_WIDTH / (screen_w + 2 * MARGIN_CM)
    view_size = (VIEW_WIDTH, round((screen_h + 2 * MARGIN_CM) * px_per_cm))

    vid = cv2.VideoCapture(VIDEO_SOURCE)
    if not vid.isOpened():
        raise SystemExit(f"Could not open video source {VIDEO_SOURCE!r}.")
    
    print("Video size: %d x %d" % (vid.get(cv2.CAP_PROP_FRAME_WIDTH), vid.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cv2.namedWindow("Gaze", cv2.WINDOW_NORMAL)

    smoothed, missed = None, HOLD_FRAMES
    calibration, calibrating, fullscreen = [], False, False
    try:
        while True:
            ok, frame = vid.read()
            if not ok:
                print("Failed to grab frame")
                break
            frame_size = (frame.shape[1], frame.shape[0])

            pts = nl.landmarks_3d(frame)            # run the face model once per frame
            nose_px = nl.nose_length_3d(pts)
            gaze = ea.estimate_gaze(pts)
            eye = ep.eye_position_cm(config, nose_cm, nose_px, gaze.eye_center, frame_size)
            look = ep.calculate_look_position(config, nose_cm, nose_px,
                                              (gaze.angle_x, gaze.angle_y),
                                              gaze.eye_center, frame_size)

            if calibrating and gaze.eyes_used:
                calibration.append((gaze.raw_angle_x, gaze.raw_angle_y))
                if len(calibration) >= CALIBRATION_FRAMES:
                    ea.calibrate(calibration)
                    calibrating, smoothed = False, None
                    print("Calibrated. Offset in degrees: x %+.1f, y %+.1f" % ea.get_calibration())

            if all(map(math.isfinite, look)):
                look = np.array(look)
                smoothed = look if smoothed is None else smoothed + SMOOTHING * (look - smoothed)
                missed = 0
            else:
                missed += 1

            note = (f"Look into the camera lens... {len(calibration)}/{CALIBRATION_FRAMES}"
                    if calibrating else "")
            cv2.imshow("Gaze", draw_screen_view(view_size, px_per_cm, (screen_w, screen_h),
                                                (lens_x, lens_y),
                                                smoothed if missed < HOLD_FRAMES else None, note))

            ea.draw_debug(frame, pts, gaze)
            preview = cv2.flip(frame, 1)            # mirror for display only
            if pts is None:
                lines = ["No face found"]
            else:
                lines = [f"distance {eye[2]:.0f} cm  (nose {nose_px:.0f} px)",
                         f"gaze x {gaze.angle_x:+.1f}  y {gaze.angle_y:+.1f} deg",
                         f"head x {gaze.head_x:+.1f}  y {gaze.head_y:+.1f} deg"]
            lines.append(note or "c: calibrate  r: reset  f: fullscreen  q: quit")
            for i, text in enumerate(lines):
                cv2.putText(preview, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
            cv2.imshow("Camera", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calibration, calibrating = [], True
            elif key == ord("r"):
                ea.set_calibration(0.0, 0.0)
                smoothed = None
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty("Gaze", cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    finally:
        vid.release()
        cv2.destroyAllWindows()
        if nl._detector is not None:    # close MediaPipe before Python shuts down
            nl._detector.close()        


if __name__ == "__main__":
    main()