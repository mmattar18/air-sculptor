import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import random

# ── Init ──────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(3, 854)
cap.set(4, 480)

mpHolistic   = mp.solutions.holistic
mpFaceMesh   = mp.solutions.face_mesh
holistic     = mpHolistic.Holistic(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mpDraw       = mp.solutions.drawing_utils
mpDrawStyles = mp.solutions.drawing_styles

# Custom drawing specs
POSE_SPEC  = mpDraw.DrawingSpec(color=(0, 255, 180), thickness=2, circle_radius=3)
POSE_CONN  = mpDraw.DrawingSpec(color=(0, 200, 255), thickness=2)
HAND_SPEC  = mpDraw.DrawingSpec(color=(255, 100, 0), thickness=2, circle_radius=3)
HAND_CONN  = mpDraw.DrawingSpec(color=(255, 200, 0), thickness=2)
FACE_SPEC  = mpDraw.DrawingSpec(color=(180, 0, 255), thickness=1, circle_radius=1)
FACE_CONN  = mpDraw.DrawingSpec(color=(100, 0, 200), thickness=1)

# ── Palette ───────────────────────────────────────────────────────────────────
COLORS = [
    (0,   0,   255),
    (255, 0,   0  ),
    (0,   255, 0  ),
    (226, 43,  138),
    (255, 255, 0  ),
    (0,   255, 255),
    (0,   0,   0  ),   # Erase
]
LABELS = ["Red", "Blue", "Green", "Purple", "Cyan", "Yellow", "Erase"]
ERASE  = (0, 0, 0)

# ── State ─────────────────────────────────────────────────────────────────────
color      = COLORS[0]
xp, yp     = 0, 0
brush_size = 8
erase_size = 40
HEADER_H   = 80
canvas     = None
undo_stack = deque(maxlen=15)
new_stroke = True
open_hand_triggered = False

# ── Falling particles ─────────────────────────────────────────────────────────
class Particle:
    def __init__(self, x, y, col):
        self.x     = float(x)
        self.y     = float(y)
        self.vx    = random.uniform(-2.0, 2.0)
        self.vy    = random.uniform(-2.0, 2.0)
        self.color = col
        self.life  = 255
        self.decay = random.randint(3, 8)
        self.size  = random.randint(2, 5)

    def update(self):
        self.vy  += 0.4
        self.x   += self.vx
        self.y   += self.vy
        self.life -= self.decay

    @property
    def alive(self):
        return self.life > 0

particles = []

def spawn_all_particles(canvas_img, count=800):
    ys, xs = np.where(np.any(canvas_img > 30, axis=2))
    if len(ys) == 0:
        return
    idx = np.random.choice(len(ys), min(count, len(ys)), replace=False)
    for i in idx:
        col = tuple(int(c) for c in canvas_img[ys[i], xs[i]])
        particles.append(Particle(xs[i], ys[i], col))

def draw_particles(layer, pts):
    for p in pts:
        if p.alive:
            alpha = p.life / 255.0
            col   = tuple(int(c * alpha) for c in p.color)
            cv2.circle(layer, (int(p.x), int(p.y)), p.size, col, -1)

# ── Gesture helpers (uses hand landmark list) ─────────────────────────────────
def finger_up(lm, tip, pip):
    return lm[tip][2] < lm[pip][2]

def is_open_hand(lm):
    return (finger_up(lm, 8,  6)  and
            finger_up(lm, 12, 10) and
            finger_up(lm, 16, 14) and
            finger_up(lm, 20, 18))

def is_fist(lm):
    return (not finger_up(lm, 8,  6)  and
            not finger_up(lm, 12, 10) and
            not finger_up(lm, 16, 14) and
            not finger_up(lm, 20, 18))

def hand_lm_list(hand_landmarks, w, h):
    return [[id, int(l.x*w), int(l.y*h)]
            for id, l in enumerate(hand_landmarks.landmark)]

# ── UI ────────────────────────────────────────────────────────────────────────
def draw_header(frame, selected_color, w):
    sw  = w // len(COLORS)
    ovl = frame.copy()
    for i, (lbl, col) in enumerate(zip(LABELS, COLORS)):
        cv2.rectangle(ovl, (i*sw, 0), ((i+1)*sw, HEADER_H), col, -1)
        if col == selected_color:
            cv2.rectangle(ovl, (i*sw+3, 3), ((i+1)*sw-3, HEADER_H-3), (255,255,255), 3)
        dark = col in [(255,255,0),(0,255,255),(0,255,0)]
        tc   = (0,0,0) if dark else (255,255,255)
        cv2.putText(ovl, lbl, (i*sw+6, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tc, 2)
    cv2.addWeighted(ovl, 0.88, frame, 0.12, 0, frame)

def draw_hud(frame, h):
    cv2.putText(frame, "Draw: 1 finger | Select: 2 fingers in top bar | Clear: open hand | Z=Undo  +/-=Size",
                (10, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160,160,160), 1)
    cv2.putText(frame, f"Brush:{brush_size}",
                (frame.shape[1]-95, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1)

# ── Main loop ─────────────────────────────────────────────────────────────────
while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

    section_w = w // len(COLORS)

    for p in particles:
        p.update()
    particles[:] = [p for p in particles if p.alive and 0 <= int(p.y) < h]

    results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # ── Draw full body skeleton ───────────────────────────────────────────────


    if results.face_landmarks:
        mpDraw.draw_landmarks(frame, results.face_landmarks,
                              mpFaceMesh.FACEMESH_FACE_OVAL, FACE_SPEC, FACE_CONN)

        mpDraw.draw_landmarks(frame, results.pose_landmarks,
                              mpHolistic.POSE_CONNECTIONS, POSE_SPEC, POSE_CONN)

    if results.left_hand_landmarks:
        mpDraw.draw_landmarks(frame, results.left_hand_landmarks,
                              mpHolistic.HAND_CONNECTIONS, HAND_SPEC, HAND_CONN)

    if results.right_hand_landmarks:
        mpDraw.draw_landmarks(frame, results.right_hand_landmarks,
                              mpHolistic.HAND_CONNECTIONS, HAND_SPEC, HAND_CONN)

    # ── Gesture detection — use right hand, fall back to left ─────────────────
    active_hand = results.right_hand_landmarks or results.left_hand_landmarks
    hand_detected = active_hand is not None

    if active_hand:
        lm = hand_lm_list(active_hand, w, h)

        x1, y1 = lm[8][1], lm[8][2]
        x2, y2 = lm[12][1], lm[12][2]
        index_up  = finger_up(lm, 8,  6)
        middle_up = finger_up(lm, 12, 10)

        # ── Open hand → fall & clear ─────────────────────────────────────────
        if is_open_hand(lm):
            if not open_hand_triggered:
                spawn_all_particles(canvas, count=800)
                canvas    = np.zeros((h, w, 3), np.uint8)
                new_stroke = True
                open_hand_triggered = True

        else:
            if is_fist(lm) or (not index_up and not middle_up):
                open_hand_triggered = False

            # ── Select color: index + middle up, hover top bar ───────────────
            if index_up and middle_up:
                xp, yp    = 0, 0
                new_stroke = True
                if y1 < HEADER_H:
                    si    = min(max(x1 // section_w, 0), len(COLORS)-1)
                    color = COLORS[si]
                cv2.rectangle(frame, (x1, y1-25), (x2, y2+25), color, cv2.FILLED)

            # ── Draw: only index up ──────────────────────────────────────────
            elif index_up and not middle_up:
                cv2.circle(frame, (x1, y1), brush_size, color, cv2.FILLED)

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                thickness = erase_size if color == ERASE else brush_size

                if color != ERASE and new_stroke:
                    undo_stack.append(canvas.copy())
                    new_stroke = False

                cv2.line(canvas, (xp, yp), (x1, y1), color, thickness)
                xp, yp = x1, y1

            else:
                xp, yp    = 0, 0
                new_stroke = True

    if not hand_detected:
        open_hand_triggered = False
        xp, yp = 0, 0

    # ── Compose ───────────────────────────────────────────────────────────────
    display  = canvas.copy()
    p_layer  = np.zeros((h, w, 3), np.uint8)
    draw_particles(p_layer, particles)
    display  = cv2.add(display, p_layer)

    gray     = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
    _, mask  = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    frame    = cv2.bitwise_and(frame, mask_3ch)
    frame    = cv2.bitwise_or(frame, display)

    draw_header(frame, color, w)
    draw_hud(frame, h)

    cv2.imshow("Air Sculptor", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('z'):
        if undo_stack:
            canvas = undo_stack.pop()
    elif key in (ord('+'), ord('=')):
        brush_size = min(50, brush_size + 2)
    elif key == ord('-'):
        brush_size = max(2, brush_size - 2)

cap.release()
cv2.destroyAllWindows()
