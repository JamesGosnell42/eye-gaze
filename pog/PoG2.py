#SabM
#Nov 15 (PoG2: tidied, single "almond" mode, fidelity checks added)
#Eye Tracking and Point of Gaze
'''
WHAT THIS DOES, every camera frame:
  1. MediaPipe (VIDEO mode) finds 478 face points, tracking from the previous frame.
  2. plausibleFace() rejects misfits (iris outside its eye, nose above eyes, teleporting eyes).
     A rejected frame changes nothing: the ripple holds its last good position.
  3. Distance:  mil math on pupil spacing  ->  focalLengthPx * 63 mm / pupil pixels
  4. X (left-right): iris shift from eye-corner midpoint -> mm (iris ruler) -> degrees (eyeball),
     plus head turn from the nose ("front sight") vs outer eye corners ("rear sight post").
  5. Y (up-down): same chain vertically, plus head tilt from the nose vs a "level" baseline
     that follows posture slowly (fast for the first 10 s, then ~45 s drift, only near center).
  6. Both angles are projected onto the screen with distance * tan(angle).
  7. Jitter control: median of recent points, dead zone, then a slow EMA glide.
  8. Display: eye points + the gaze ripple.

KEYS:  r = experimenter reset (back to how the program starts)
       q = quit
'''
import cv2
import math
import numpy as np
import time
import mediapipe as mp
from collections import deque

from mediapipe.tasks import python #grab folder named python
from mediapipe.tasks.python import vision #grab folder named vision


#---------------------------------------------------------------- face model
#point at trained brain, similar to xml path for CascadeClassifier
modelLocation = python.BaseOptions(model_asset_path='face_landmarker.task')
landmarkerSettings = vision.FaceLandmarkerOptions(
    base_options=modelLocation,
    running_mode=vision.RunningMode.VIDEO,      #track frame to frame instead of guessing fresh each frame
    num_faces=1,
    min_face_detection_confidence=0.6,          #defaults are 0.5; higher = reject shaky fits
    min_face_presence_confidence=0.6,
    min_tracking_confidence=0.6
)
faceFinder = vision.FaceLandmarker.create_from_options(landmarkerSettings)


#---------------------------------------------------------------- camera + screen
vid = cv2.VideoCapture(0)
camWidth = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))     #1920 on the MacBook camera
assumedFOV = 60.0                                     #horizontal field of view guess
focalLengthPx = (camWidth / 2) / math.tan(math.radians(assumedFOV / 2))

screenWidthMM = 302.0      #14-inch MacBook Pro visible width
screenPxW = 1512           #"looks like" width
screenPxH = 982            #"looks like" height
PixelXMM = screenPxW / screenWidthMM
cameraAboveMM = 8.0        #lens sits ~8 mm above the screen's top edge


#---------------------------------------------------------------- anatomy / tuning constants
StandardIris = 11.7        #adult iris width in mm (the ruler inside the eye)
pupilSpacingMM = 63.0      #adult pupil-to-pupil distance (the ruler for distance)
noseDepthRatio = 2.5       #outer-corner span / nose protrusion, rough
vertGain = 1.0             #MediaPipe under-reports up/down iris movement; raise if Y moves too little

#---------------------------------------------------------------- "level" head tilt: slow drift correction
neutralPitchRat = None        #"level" head tilt: set on the first good frame, then drifts slowly
levelTimeConstant = 45.0      #seconds for "level" to mostly catch up with a new posture
warmupSeconds = 10.0          #at the start, adapt fast so a bad first frame gets fixed quickly
warmupTimeConstant = 3.0
warmupStart = time.time()
lastFrameTime = time.time()


#---------------------------------------------------------------- jitter control settings
recentGaze = deque(maxlen=15)    #median over ~half a second
smoothX = None                   #smoothed gaze, carried from frame to frame
smoothY = None
smoothAlpha = 0.07               #each frame moves 7% toward the new point (lower = steadier)
deadZonePx = 30                  #changes smaller than this (screen px) are ignored


#---------------------------------------------------------------- misfit rejection state
lastPupilMid = None      #pupil midpoint from the last frame we accepted
rejectStreak = 0         #how many frames in a row we've rejected

rippleStart = time.time()        #one clock for the ripple, MediaPipe timestamps, and later the data log


#---------------------------------------------------------------- helper functions
def rippleGaze(canvas, xCord, yCord, rippleStart, rippleColor=(255, 60, 0)):
    '''Concentric rings fading in and out at (xCord, yCord).'''
    ringGap = .3
    ringLife = .5
    cycle = ringGap * 3
    phase = (time.time() - rippleStart) % cycle
    for n in range(3):
        ringAge = phase - n * ringGap
        if ringAge < 0:
            ringAge += cycle
        if ringAge < ringLife:
            progress = ringAge / ringLife
            fade = math.sin(math.pi * progress)
            ringRadius = int(4 + n * 4 + progress * 3)
            ringLayer = canvas.copy()
            cv2.circle(ringLayer, (xCord, yCord), ringRadius, rippleColor, 2)
            cv2.addWeighted(ringLayer, fade, canvas, 1 - fade, 0, canvas)


def eyeAngle(shiftMM):
    '''Iris shift (mm) -> eye rotation (degrees): shift = radius * sin(angle).'''
    sineValue = shiftMM / 11.0                       #eyeball radius
    sineValue = max(-1.0, min(1.0, sineValue))       #keep between -1 and 1 so asin can't crash
    return math.degrees(math.asin(sineValue))


def plausibleFace(face, frameW, frameH):
    '''True if the landmarks make anatomical sense; False for misfits.'''
    global lastPupilMid, rejectStreak
    point = lambda i: (face[i].x * frameW, face[i].y * frameH)

    #a. each iris must sit inside its own eye: between the corners, between the lids
    for outer, inner, top, bottom, iris in ((33, 133, 159, 145, 468), (263, 362, 386, 374, 473)):
        irisX, irisY = point(iris)
        leftX, rightX = sorted([point(outer)[0], point(inner)[0]])
        margin = 0.3 * (rightX - leftX)
        if not (leftX <= irisX <= rightX):
            rejectStreak += 1
            return False
        if not (point(top)[1] - margin <= irisY <= point(bottom)[1] + margin):
            rejectStreak += 1
            return False

    #b. the nose tip must be below the eyes
    if point(1)[1] <= max(point(33)[1], point(263)[1]):
        rejectStreak += 1
        return False

    #c. no teleporting: eyes can't jump more than half an eye-spacing in one frame
    pupilA, pupilB = point(468), point(473)
    pupilMid = ((pupilA[0] + pupilB[0]) / 2, (pupilA[1] + pupilB[1]) / 2)
    eyeSpacing = math.dist(pupilA, pupilB)
    if lastPupilMid is not None and rejectStreak < 10:      #after 10 rejects, accept the new position
        if math.dist(pupilMid, lastPupilMid) > 0.5 * eyeSpacing:
            rejectStreak += 1
            return False

    lastPupilMid = pupilMid
    rejectStreak = 0
    return True


#---------------------------------------------------------------- main loop
keepRunning = True
while keepRunning:
    ret, frame = vid.read()

    if ret:
        colorFix = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frameH, frameW = frame.shape[:2]

        #adapter wrap: MediaPipe gets the RGB (colour-fixed) picture
        mediapipeFrame = mp.Image(image_format=mp.ImageFormat.SRGB, data=colorFix)
        timestampMs = int((time.time() - rippleStart) * 1000)          #VIDEO mode needs a rising timestamp
        faceResult = faceFinder.detect_for_video(mediapipeFrame, timestampMs)

        faceOK = len(faceResult.face_landmarks) > 0 and plausibleFace(faceResult.face_landmarks[0], frameW, frameH)
        if faceOK:
            #---- point map breakdown ----
            faceMain = faceResult.face_landmarks[0]
            irisA = faceMain[468:473]                                        #center + 4 edge points
            irisB = faceMain[473:478]
            eyeA = [faceMain[33], faceMain[133], faceMain[159], faceMain[145]]    #outer, inner, top lid, bottom lid
            eyeB = [faceMain[263], faceMain[362], faceMain[386], faceMain[374]]
            noseTip = faceMain[1]

            #personal fix: MediaPipe places the inner corner a bit low; nudge it up 12% of eye width
            eyeWidthA = math.dist((eyeA[0].x * frameW, eyeA[0].y * frameH),
                                  (eyeA[1].x * frameW, eyeA[1].y * frameH))
            eyeWidthB = math.dist((eyeB[0].x * frameW, eyeB[0].y * frameH),
                                  (eyeB[1].x * frameW, eyeB[1].y * frameH))
            nudgeA = 0.12 * eyeWidthA
            nudgeB = 0.12 * eyeWidthB

            #---- distance: mil math on pupil spacing ----
            pupilDis = math.dist((irisA[0].x * frameW, irisA[0].y * frameH),
                                 (irisB[0].x * frameW, irisB[0].y * frameH))
            distanceMilm = focalLengthPx * pupilSpacingMM / pupilDis

            #---- iris ruler: each iris's width in pixels ----
            irisWpixelA = math.dist((irisA[1].x * frameW, irisA[1].y * frameH),
                                    (irisA[3].x * frameW, irisA[3].y * frameH))
            irisWpixelB = math.dist((irisB[1].x * frameW, irisB[1].y * frameH),
                                    (irisB[3].x * frameW, irisB[3].y * frameH))

            #---- head: rear sight post (outer corners) vs front sight (nose tip) ----
            rearSightPostX = (eyeA[0].x + eyeB[0].x) / 2
            rearSightPostY = (eyeA[0].y + eyeB[0].y) / 2
            eyeDistancex = abs(eyeA[0].x - eyeB[0].x)
            headRotRat = (noseTip.x - rearSightPostX) / eyeDistancex
            headPitchRat = (noseTip.y - rearSightPostY) / eyeDistancex

            #---- X: left-right ----
            eyeCenterR = (eyeA[0].x + eyeA[1].x) / 2 * frameW
            eyeCenterL = (eyeB[0].x + eyeB[1].x) / 2 * frameW
            irisShiftR = irisA[0].x * frameW - eyeCenterR
            irisShiftL = irisB[0].x * frameW - eyeCenterL
            shiftA_mm = irisShiftR * StandardIris / irisWpixelA
            shiftB_mm = irisShiftL * StandardIris / irisWpixelB
            eYaw = (eyeAngle(shiftA_mm) + eyeAngle(shiftB_mm)) / 2

            headYaw = math.degrees(math.atan(headRotRat * noseDepthRatio))
            gazeYaw = eYaw + headYaw
            gazeXmm = -distanceMilm * math.tan(math.radians(gazeYaw))      #minus: camera image is not mirrored
            gazeScreenX = screenPxW / 2 + gazeXmm * PixelXMM

            #---- Y: up-down ----
            eyeCenterRY = (eyeA[0].y * frameH + (eyeA[1].y * frameH - nudgeA)) / 2   #nudged inner corner
            eyeCenterLY = (eyeB[0].y * frameH + (eyeB[1].y * frameH - nudgeB)) / 2
            irisShiftRY = irisA[0].y * frameH - eyeCenterRY
            irisShiftLY = irisB[0].y * frameH - eyeCenterLY
            shiftAY_mm = irisShiftRY * StandardIris / irisWpixelA
            shiftBY_mm = irisShiftLY * StandardIris / irisWpixelB
            ePitch = vertGain * (eyeAngle(shiftAY_mm) + eyeAngle(shiftBY_mm)) / 2

            #---- slow drift correction for "level" head tilt ----
            now = time.time()
            frameGap = min(now - lastFrameTime, 0.1)        #cap: a long gap (face lost) can't cause a big jump
            lastFrameTime = now
            if neutralPitchRat is None:
                neutralPitchRat = headPitchRat               #starting point
            inWarmup = (now - warmupStart) < warmupSeconds
            nearCenter = (smoothX is not None
                          and abs(smoothX - screenPxW / 2) < 0.25 * screenPxW
                          and abs(smoothY - screenPxH / 2) < 0.25 * screenPxH)
            if inWarmup or nearCenter:                       #only learn "level" when it's safe
                timeConstant = warmupTimeConstant if inWarmup else levelTimeConstant
                driftRate = 1 - math.exp(-frameGap / timeConstant)
                neutralPitchRat = neutralPitchRat + driftRate * (headPitchRat - neutralPitchRat)
            headPitch = math.degrees(math.atan((headPitchRat - neutralPitchRat) * noseDepthRatio))
            gazePitch = ePitch + headPitch
            gazeYmm = distanceMilm * math.tan(math.radians(gazePitch))
            gazeScreenY = (gazeYmm - cameraAboveMM) * PixelXMM

            #---- jitter control ----
            #1. median of recent points: single wild frames get outvoted
            recentGaze.append((gazeScreenX, gazeScreenY))
            medianX = float(np.median([gazePoint[0] for gazePoint in recentGaze]))
            medianY = float(np.median([gazePoint[1] for gazePoint in recentGaze]))

            #2. dead zone + slow EMA: ignore small changes, glide toward real ones
            if smoothX is None:
                smoothX, smoothY = medianX, medianY
            else:
                moveDistance = math.dist((medianX, medianY), (smoothX, smoothY))
                if moveDistance > deadZonePx:
                    smoothX = smoothX + smoothAlpha * (medianX - smoothX)
                    smoothY = smoothY + smoothAlpha * (medianY - smoothY)

            #---- display: eye points (inner corners nudged) + nose ----
            for eyePoint in eyeA + eyeB:
                dotX = int(eyePoint.x * frameW)
                dotY = int(eyePoint.y * frameH)
                if eyePoint is eyeA[1]:
                    dotY = int(eyePoint.y * frameH - nudgeA)
                if eyePoint is eyeB[1]:
                    dotY = int(eyePoint.y * frameH - nudgeB)
                cv2.circle(frame, (dotX, dotY), 2, (0, 255, 0), -1)
            cv2.circle(frame, (int(noseTip.x * frameW), int(noseTip.y * frameH)), 4, (255, 100, 20), -1)

        #---- ripple: drawn every frame once we have a gaze; holds still on rejected frames ----
        if smoothX is not None:
            rippleX = int(smoothX * frameW / screenPxW)       #screen pixels -> frame pixels
            rippleY = int(smoothY * frameH / screenPxH)
            rippleGaze(frame, rippleX, rippleY, rippleStart)

        cv2.imshow("PoG2", frame)

    #---- keys ----
    framekey = cv2.waitKey(1) & 0xFF
    if framekey == ord('r'):         #experimenter reset: back to how the program starts
        neutralPitchRat = None
        warmupStart = time.time()    #restart the fast warm-up
        recentGaze.clear()
        smoothX = smoothY = None
        lastPupilMid = None
        rejectStreak = 0
    keepRunning = ret and framekey != ord('q')

vid.release()
cv2.destroyAllWindows()