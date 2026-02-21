import cv2
import mediapipe as mp
import numpy as np
import datetime

# ---------------- INIT ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=2
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

canvas = None
prev_x, prev_y = 0, 0
brush_thickness = 6
eraser_thickness = 40
fullscreen = False
is_eraser = False

# IMPORTANT: Dark gray instead of pure black
DRAW_BLACK = (30, 30, 30)      # looks black
ERASE_COLOR = (0, 0, 0)        # real erase

# Colors (BGR)
colors = [
    ("blue", (255,0,0)),
    ("green", (0,255,0)),
    ("red", (0,0,255)),
    ("yellow", (0,255,255)),
    ("violet", (255,0,255)),
    ("black", DRAW_BLACK),
    ("white", (255,255,255)),
    ("eraser", (255,255,255))
]

current_color = (255,0,0)

# ---------------- Finger Detection ----------------
def fingers_up(hand):
    tips = [8,12,16,20]
    fingers = []
    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

def is_draw_mode(hand):
    f = fingers_up(hand)
    return f[0] == 1 and f[1] == 0

def is_selection_mode(hand):
    f = fingers_up(hand)
    return f[0] == 1 and f[1] == 1

def is_fist(hand):
    return sum(fingers_up(hand)) == 0

# ---------------- MAIN LOOP ----------------
cv2.namedWindow("Air Drawing Pro", cv2.WINDOW_NORMAL)

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame,1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    right_hand = None
    left_hand = None

    if result.multi_hand_landmarks:
        for idx, handLms in enumerate(result.multi_hand_landmarks):
            label = result.multi_handedness[idx].classification[0].label
            if label == "Right":
                right_hand = handLms
            elif label == "Left":
                left_hand = handLms

    # LEFT HAND CLEAR
    if left_hand and is_fist(left_hand):
        canvas = np.zeros_like(frame)

    # RIGHT HAND
    if right_hand:
        mp_draw.draw_landmarks(frame, right_hand, mp_hands.HAND_CONNECTIONS)

        h, w, _ = frame.shape
        index_tip = right_hand.landmark[8]
        x = int(index_tip.x * w)
        y = int(index_tip.y * h)

        x_start = 20
        block_width = 90
        block_height = 50
        spacing = 105

        for i,(name,col) in enumerate(colors):
            x_pos = x_start + i*spacing

            cv2.rectangle(frame,(x_pos,20),
                          (x_pos+block_width,20+block_height),
                          col,-1)

            if name == "white":
                cv2.rectangle(frame,(x_pos,20),
                              (x_pos+block_width,20+block_height),
                              (0,0,0),2)

            if name == "eraser":
                cv2.putText(frame,"ERASER",
                            (x_pos+5,50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,(0,0,0),2)

            if is_selection_mode(right_hand):
                if x_pos < x < x_pos+block_width and 20 < y < 20+block_height:
                    if name == "eraser":
                        is_eraser = True
                    else:
                        current_color = col
                        is_eraser = False

        # DRAWING
        if is_draw_mode(right_hand):
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x, y

            if is_eraser:
                cv2.line(canvas,(prev_x,prev_y),(x,y),
                         ERASE_COLOR, eraser_thickness)
            else:
                cv2.line(canvas,(prev_x,prev_y),(x,y),
                         current_color, brush_thickness)

            prev_x, prev_y = x, y
        else:
            prev_x, prev_y = 0,0
    else:
        prev_x, prev_y = 0,0

    # MASK BLENDING
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)

    frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
    canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)

    display_frame = cv2.add(frame_bg, canvas_fg)

    cv2.putText(display_frame,
                "Index=Draw | 2 Fingers=Select | Left Fist=Clear | S=Save | F=Fullscreen",
                (20,100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,(255,255,255),1)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

    if key == ord('s'):
        filename = datetime.datetime.now().strftime(
            "airdraw_%Y%m%d_%H%M%S.png"
        )
        cv2.imwrite(filename, display_frame)
        print("Saved:", filename)

    if key == ord('f'):
        fullscreen = not fullscreen
        if fullscreen:
            cv2.setWindowProperty("Air Drawing Pro",
                                  cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty("Air Drawing Pro",
                                  cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_NORMAL)

    cv2.imshow("Air Drawing Pro",display_frame)

cap.release()
cv2.destroyAllWindows()
