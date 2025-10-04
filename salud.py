# salud.py
from __future__ import annotations
from flask import Blueprint, render_template, Response, session, redirect, url_for
from functools import wraps
import cv2 as cv
import mediapipe as mp
import numpy as np
import os, time, math
from collections import deque, Counter

from model import KeyPointClassifier
from cv_utils import (
    calc_landmark_list, pre_process_landmark, draw_landmarks
)

# ----------------- Auth helpers locales (igual que en otros módulos) -----------------
def login_required(f):
    @wraps(f)
    def wrap(*args, **kwargs):
        if 'usuario' in session:
            return f(*args, **kwargs)
        return redirect(url_for('login'))
    return wrap

def role_required(*roles):
    roles_norm = [r.lower() for r in roles]
    def deco(f):
        @wraps(f)
        def wrap(*args, **kwargs):
            u = session.get('usuario')
            if not u:
                return redirect(url_for('login'))
            rol = (u.get('rol') or '').strip().lower() if isinstance(u, dict) else None
            if rol not in roles_norm:
                return "No autorizado para esta sección.", 403
            return f(*args, **kwargs)
        return wrap
    return deco

# ----------------- Blueprint -----------------
salud_bp = Blueprint('salud', __name__)

# Receptor opcional del Hands global
_hands = None
def set_hands(hands_instance):
    """Permite reutilizar el 'hands' ya creado en app.py para no duplicar recursos."""
    global _hands
    _hands = hands_instance

# ----------------- Rutas -----------------
@salud_bp.route('/salud')
@login_required
@role_required('estudiante')
def pagina_salud():
    return render_template("salud.html")

@salud_bp.route('/video_salud')
@login_required
@role_required('estudiante')   # o 'servicio' si prefieres
def video_salud():
    return Response(gen_frames_salud(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ----------------- Reconocimiento SALUD -----------------
# Rutas y modelo propios del módulo
SALUD_DIR         = os.path.join('model', 'keypoint_classifier', 'SALUD_model')
SALUD_LABELS_PATH = os.path.join(SALUD_DIR, 'salud_label.csv')
SALUD_TFLITE_PATH = os.path.join(SALUD_DIR, 'salud.tflite')

# Clasificador SALUD (fallback al default si hiciera falta)
try:
    _salud_cls = KeyPointClassifier(model_path=SALUD_TFLITE_PATH)
except Exception:
    _salud_cls = KeyPointClassifier()

# Lee labels salud (independiente del main)
def _read_labels_fallback(path):
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8-sig') as f:
        return [ln.strip() for ln in f if ln.strip()]

# Helpers de plano
EDGE_EPS = 0.04   # umbral para ejes

def _norm_offsets(x, y, w, h):
    cx, cy = w / 2.0, h / 2.0
    dx = (x - cx) / float(w)
    dy = -(y - cy) / float(h)   # + arriba
    return dx, dy

def _quadrant_from_tip(dx, dy, eps=EDGE_EPS):
    if abs(dx) < eps or abs(dy) < eps: return 0
    if dx >  eps and dy >  eps: return 1
    if dx < -eps and dy >  eps: return 2
    if dx < -eps and dy < -eps: return 3
    if dx >  eps and dy < -eps: return 4
    return 0

def gen_frames_salud():
    """
    SALUD_model (bimanual por sílabas, con voto por mano y 'gate' por cuadrantes para tuberculosis).
    """
    global _hands, _salud_cls

    # Labels
    salu_labels = _read_labels_fallback(SALUD_LABELS_PATH)
    if not salu_labels:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "Sin labels en SALUD_model/salud_label.csv", (30, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return
    id2name = {i: (n or '').strip().lower() for i, n in enumerate(salu_labels)}

    # Hands: si no nos pasaron uno desde app.py, creamos uno local
    if _hands is None:
        mp_hands = mp.solutions.hands
        _hands_local = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        hands = _hands_local
    else:
        hands = _hands

    # Parámetros
    STABLE_VOTES   = 3
    VOTE_WINDOW    = 9
    GAP_WINDOW     = 3.0
    SHOW_FINAL     = 2.2
    COOLDOWN_EXTRA = 0.8

    # Palabras (2 partes)
    sequences = {
        "hinchado":     ["hinch", "ado"],
        "tuberculosis": ["tubercu", "losis"],  # limitada a Q3/Q4
    }
    pair_state = {w: {"stage": "idle", "t0": 0.0} for w in sequences.keys()}

    # Cámara
    cap = cv.VideoCapture(0)
    cap.set(cv.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv.CAP_PROP_FPS, 30)

    votes_L = deque(maxlen=VOTE_WINDOW)
    votes_R = deque(maxlen=VOTE_WINDOW)

    show_word, show_until = "", 0.0
    cooldown_until = 0.0
    blocked_word = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            # Ejes
            cx, cy = w//2, h//2
            cv.line(debug, (cx, 0), (cx, h), (70,70,70), 1)
            cv.line(debug, (0, cy), (w, cy), (70,70,70), 1)
            cv.putText(debug, "Q2", (10, 22),     cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2)
            cv.putText(debug, "Q1", (w-60, 22),   cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2)
            cv.putText(debug, "Q3", (10, h-10),   cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2)
            cv.putText(debug, "Q4", (w-60, h-10), cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2)

            # MP
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB); rgb.flags.writeable = False
            results = hands.process(rgb); rgb.flags.writeable = True

            now = time.time()
            row_y = 30
            currL = currR = ""
            quadL = quadR = 0

            if results and getattr(results, "multi_hand_landmarks", None):
                try:
                    pairs = list(zip(results.multi_hand_landmarks, results.multi_handedness))
                except Exception:
                    pairs = [(hl, None) for hl in results.multi_hand_landmarks]

                for hl, handed in pairs:
                    lm = calc_landmark_list(debug, hl)
                    debug = draw_landmarks(debug, lm)
                    feats = pre_process_landmark(lm)

                    try:
                        cid = int(_salud_cls(feats))
                    except Exception:
                        cid = -1
                    name = id2name.get(cid, "")

                    # lado
                    try:
                        side = (handed.classification[0].label or "").lower()  # 'left'/'right'
                    except Exception:
                        side = ""

                    # cuadrante por punto 8
                    try:
                        x8, y8 = lm[8]
                    except Exception:
                        x8, y8 = w//2, h//2
                    dx, dy = _norm_offsets(x8, y8, w, h)
                    q = _quadrant_from_tip(dx, dy, EDGE_EPS)
                    if side == "left":
                        quadL = q
                    elif side == "right":
                        quadR = q

                    if name:
                        if side == "left":
                            votes_L.append(name)
                        elif side == "right":
                            votes_R.append(name)
                        else:
                            (votes_L if len(votes_L) <= len(votes_R) else votes_R).append(name)

                    tag = f"{side.capitalize()}: {(name or '—').upper()}  (Q{q or 0})"
                    cv.putText(debug, tag, (10, row_y), cv.FONT_HERSHEY_SIMPLEX, 0.65,
                               (220,255,220) if name else (180,180,180), 2, cv.LINE_AA)
                    row_y += 24

            # rótulos estables por mano
            def stable_label(vd):
                if not vd: return ""
                lbl, cnt = Counter(vd).most_common(1)[0]
                return lbl if cnt >= 3 else ""

            currL = stable_label(votes_L)
            currR = stable_label(votes_R)

            # combinación por palabra
            fired = None
            for word, parts in sequences.items():
                if len(parts) != 2:
                    continue
                p1, p2 = parts[0].lower(), parts[1].lower()

                # simultánea
                if ((currL == p1 and currR == p2) or (currL == p2 and currR == p1)):
                    fired = word
                    pair_state[word] = {"stage": "idle", "t0": 0.0}
                    break

                # ambas en p1 -> esperar cambio a p2
                st = pair_state[word]
                if currL == p1 and currR == p1:
                    if st["stage"] != "p1_locked":
                        st["stage"], st["t0"] = "p1_locked", now
                else:
                    if st["stage"] == "p1_locked":
                        if (now - st["t0"]) <= 3.0 and (currL == p2 or currR == p2):
                            fired = word
                            st["stage"], st["t0"] = "idle", 0.0
                            break
                        if (now - st["t0"]) > 3.0 and currL != p1 and currR != p1:
                            st["stage"], st["t0"] = "idle", 0.0

            # Gate por cuadrante para tuberculosis (Q3/Q4)
            if fired and fired.lower() == "tuberculosis":
                allowed = {3, 4}
                hands_quads = []
                if currL: hands_quads.append(quadL)
                if currR: hands_quads.append(quadR)
                if (not hands_quads) or (not all(q in allowed for q in hands_quads)):
                    fired = None

            # latch/cooldown
            if fired and (now >= cooldown_until) and (blocked_word is None or blocked_word != fired):
                show_word = fired.upper()
                show_until = now + SHOW_FINAL
                cooldown_until = now + SHOW_FINAL + COOLDOWN_EXTRA
                blocked_word = fired
                votes_L.clear(); votes_R.clear()

            # liberar bloqueo cuando ya no estamos en ninguna sílaba de la palabra
            if blocked_word:
                parts = sequences.get(blocked_word, [])
                if parts and (currL not in parts) and (currR not in parts):
                    blocked_word = None

            cv.putText(debug, "Reconocimiento: SALUD_model (bimanual por sílabas)", (10, h - 18),
                       cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv.LINE_AA)

            if show_word and now <= show_until:
                frac = max(0.0, 1.0 - (show_until - now) / SHOW_FINAL)
                scale = 1.45
                (tw, th), _ = cv.getTextSize(show_word, cv.FONT_HERSHEY_SIMPLEX, scale, 4)
                margin = 20
                x0 = margin
                x1 = max(margin, w - tw - margin)
                x  = int(x0 + (x1 - x0) * frac)
                y  = int(h * 0.82) + int(10 * math.sin(frac * math.pi))
                cv.putText(debug, show_word, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale,
                           (50, 255, 50), 4, cv.LINE_AA)
            elif now > show_until:
                show_word = ""

            # emitir
            try:
                _, buffer = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                break

            time.sleep(0.002)

    finally:
        try: cap.release()
        except: pass
