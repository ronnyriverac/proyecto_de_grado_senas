# saludos.py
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

# -------- auth helpers locales ----------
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

# -------- blueprint ----------
saludos_bp = Blueprint('saludos', __name__)

# Permite reutilizar la misma instancia de MediaPipe Hands creada en app.py
_hands = None
def set_hands(hands_instance):
    global _hands
    _hands = hands_instance

# Rutas
@saludos_bp.route('/saludos')
@login_required
@role_required('estudiante')   # cambia a ('estudiante','servicio') si quieres
def pagina_saludos():
    return render_template('saludos.html')

@saludos_bp.route('/video_saludos')
@login_required
@role_required('estudiante')
def video_saludos():
    return Response(gen_frames_saludos(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ----------- config modelo/labels Saludos -----------
SALUDOS_DIR         = os.path.join('model', 'keypoint_classifier', 'modelo_saludos')
SALUDOS_LABELS_PATH = os.path.join(SALUDOS_DIR, 'saludos_label.csv')
SALUDOS_TFLITE_PATH = os.path.join(SALUDOS_DIR, 'Asaludos.tflite')

def _read_labels(path):
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8-sig') as f:
        return [ln.strip() for ln in f if ln.strip()]

# Intentar el modelo específico de saludos; si falla, cargar el default
try:
    _saludos_cls = KeyPointClassifier(model_path=SALUDOS_TFLITE_PATH)
except Exception:
    _saludos_cls = KeyPointClassifier()

# Gates/zonas
EDGE_EPS     = 0.04
GATE_X_HALF  = 0.18
GATE_Y_TOP   = -0.06
GATE_Y_BOTTOM= -0.55

def gen_frames_saludos():
    """
    Reconoce palabras entrenadas del grupo 'saludos' y muestra SOLO la palabra final:
      - 'hola'     → cuadrante 1 (arriba-derecha) o por sílabas 'ho'+'la'
      - 'gracias'  → franja rectangular central inferior o por sílabas 'gra'+'cias'
      - 'si'       → secuencia S → I
    """
    global _hands, _saludos_cls

    labels = _read_labels(SALUDOS_LABELS_PATH)
    if not labels:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "sin labels en modelo_saludos/saludos_label.csv", (30, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2, cv.LINE_AA)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    # normalizador simple (minúsculas, sin tildes)
    def _norm(s: str) -> str:
        s = (s or '').strip().lower()
        return (s.replace('á','a').replace('é','e').replace('í','i')
                 .replace('ó','o').replace('ú','u'))

    id2name = {i: (n or '').strip() for i, n in enumerate(labels)}
    name2id = {_norm(n): i for i, n in enumerate(labels)}

    def gate_for(label_norm):
        if label_norm in ("hola","ho","la"):
            return ("quadrant", 1)  # Q1
        if label_norm in ("gracias","gra","cias"):
            return ("bbox", (-GATE_X_HALF, GATE_X_HALF, GATE_Y_BOTTOM, GATE_Y_TOP))
        if label_norm in ("s","i"):
            return ("any", None)
        return ("any", None)

    # Hands: usa la global inyectada, o crea local si no existe
    if _hands is None:
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
    else:
        hands = _hands

    # --- Abrir cámara de forma robusta (Windows usa CAP_DSHOW si existe) ---
    cap = cv.VideoCapture(0, cv.CAP_DSHOW) if hasattr(cv, "CAP_DSHOW") else cv.VideoCapture(0)

    # Setear propiedades con fallback (algunas builds no tienen las constantes)
    try:
        if hasattr(cv, "CAP_PROP_FRAME_WIDTH"):
            cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        else:
            cap.set(3, 640)   # 3 = FRAME_WIDTH

        if hasattr(cv, "CAP_PROP_FRAME_HEIGHT"):
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
        else:
            cap.set(4, 480)   # 4 = FRAME_HEIGHT

        if hasattr(cv, "CAP_PROP_FPS"):
            cap.set(cv.CAP_PROP_FPS, 30)
        else:
            cap.set(5, 30)    # 5 = FPS
    except Exception:
        pass

    # Si no abre, emite un frame negro para no romper el stream
    if not cap.isOpened():
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "No se pudo abrir la camara (idx 0)", (30, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv.LINE_AA)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            time.sleep(0.05)
        return

    # Buffers/estados
    vote_buf = deque(maxlen=7)
    STABLE_VOTES  = 3
    SHOW_FINAL    = 2.0
    show_word     = ""
    show_until    = 0.0
    refractory_until = 0.0
    GAP_WINDOW = 3.0

    # FSM para SI (S -> I)
    s_locked = i_locked = False
    t_s = t_i = 0.0

    # Utilidades de plano
    def norm_offsets(x, y, w, h):
        cx, cy = w/2.0, h/2.0
        dx = (x - cx) / float(w)
        dy = - (y - cy) / float(h)  # + arriba
        return dx, dy

    def quadrant_from_tip(dx, dy, eps=EDGE_EPS):
        if abs(dx) < eps or abs(dy) < eps: return 0
        if dx >  eps and dy >  eps: return 1
        if dx < -eps and dy >  eps: return 2
        if dx < -eps and dy < -eps: return 3
        if dx >  eps and dy < -eps: return 4
        return 0

    def draw_axes(img):
        h, w = img.shape[:2]
        cx, cy = w//2, h//2
        cv.line(img, (cx, 0), (cx, h), (70,70,70), 1)
        cv.line(img, (0, cy), (w, cy), (70,70,70), 1)

    def draw_gracias_zone(img):
        h, w = img.shape[:2]
        cx, cy = w/2.0, h/2.0
        x_left  = int(cx + (-GATE_X_HALF) * w)
        x_right = int(cx + ( GATE_X_HALF) * w)
        y_top_px    = int(cy - (GATE_Y_TOP)    * h)
        y_bottom_px = int(cy - (GATE_Y_BOTTOM) * h)
        y1 = min(y_top_px, y_bottom_px); y2 = max(y_top_px, y_bottom_px)
        cv.rectangle(img, (x_left, y1), (x_right, y2), (120, 90, 40), 1)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            draw_axes(debug)
            draw_gracias_zone(debug)

            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB); rgb.flags.writeable = False
            results = hands.process(rgb); rgb.flags.writeable = True

            now = time.time()

            if results and results.multi_hand_landmarks:
                try:
                    pairs = list(zip(results.multi_hand_landmarks, results.multi_handedness))
                except Exception:
                    pairs = [(hl, None) for hl in results.multi_hand_landmarks]

                for hl, _handed in pairs:
                    lm = calc_landmark_list(debug, hl)
                    debug = draw_landmarks(debug, lm)

                    feats = pre_process_landmark(lm)
                    try:
                        pid = int(_saludos_cls(feats))
                    except Exception:
                        pid = -1
                    raw_name = id2name.get(pid, '')
                    name_norm = _norm(raw_name)

                    x8, y8 = lm[8]
                    dx, dy = norm_offsets(x8, y8, w, h)

                    gtype, gval = gate_for(name_norm)
                    ok_gate = False
                    if gtype == "any":
                        ok_gate = True
                    elif gtype == "quadrant":
                        ok_gate = (quadrant_from_tip(dx, dy, EDGE_EPS) == int(gval))
                    elif gtype == "bbox":
                        xmin, xmax, ymin, ymax = gval
                        ok_gate = (xmin <= dx <= xmax) and (ymin <= dy <= ymax)

                    cv.circle(debug, (x8, y8), 6, (0,255,0) if ok_gate else (140,140,140), -1)

                    if name_norm and ok_gate:
                        vote_buf.append(name_norm)

            counts = Counter(vote_buf)

            hola_ok = ("hola" in name2id and counts.get("hola", 0) >= STABLE_VOTES) or \
                      (counts.get("ho", 0) >= STABLE_VOTES and counts.get("la", 0) >= STABLE_VOTES)

            gracias_ok = ("gracias" in name2id and counts.get("gracias", 0) >= STABLE_VOTES) or \
                         (counts.get("gra", 0) >= STABLE_VOTES and counts.get("cias", 0) >= STABLE_VOTES)

            cnt_s = counts.get("s", 0)
            cnt_i = counts.get("i", 0)

            if not s_locked and cnt_s >= STABLE_VOTES:
                s_locked = True
                t_s = now
                vote_buf.clear()
            elif s_locked and not i_locked:
                if (now - t_s) > GAP_WINDOW:
                    s_locked = False
                elif cnt_i >= STABLE_VOTES:
                    i_locked = True
                    t_i = now

            si_ok = s_locked and i_locked

            if now >= refractory_until:
                if hola_ok:
                    show_word = "HOLA"; show_until = now + SHOW_FINAL
                    refractory_until = show_until
                    vote_buf.clear(); s_locked = i_locked = False
                elif gracias_ok:
                    show_word = "GRACIAS"; show_until = now + SHOW_FINAL
                    refractory_until = show_until
                    vote_buf.clear(); s_locked = i_locked = False
                elif si_ok:
                    show_word = "SI"; show_until = now + SHOW_FINAL
                    refractory_until = show_until
                    vote_buf.clear(); s_locked = i_locked = False

            if show_word and now <= show_until:
                frac = max(0.0, 1.0 - (show_until - now) / SHOW_FINAL)
                scale = 1.35
                (tw, th), _ = cv.getTextSize(show_word, cv.FONT_HERSHEY_SIMPLEX, scale, 4)
                margin = 20
                x0 = margin; x1 = max(margin, w - tw - margin)
                x = int(x0 + (x1 - x0) * frac)
                y = int(h*0.78) + int(10 * math.sin(frac * math.pi))
                cv.putText(debug, show_word, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, (50,255,50), 4, cv.LINE_AA)
            elif now > show_until:
                show_word = ""

            try:
                _, buffer = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                break

            time.sleep(0.002)

    finally:
        try:
            cap.release()
        except:
            pass
