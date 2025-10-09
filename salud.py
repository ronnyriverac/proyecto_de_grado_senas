# salud.py
from __future__ import annotations
from flask import Blueprint, render_template, Response, session, redirect, url_for
from functools import wraps
import cv2 as cv
import mediapipe as mp
import numpy as np
import os, time, math
from collections import deque, Counter
from flask import Blueprint, render_template, Response, session, redirect, url_for, request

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
@role_required('estudiante')
def video_salud():
    raw = (request.args.get('hands') or request.args.get('h') or 'auto').strip().lower()
    if raw in ('1', 'one'):
        hands_mode = 1
    elif raw in ('2', 'two'):
        hands_mode = 2
    else:
        hands_mode = 0  # auto: habilita 1 mano y 2 manos según la palabra
    return Response(
        gen_frames_salud(assembly_hands=hands_mode),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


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
def gen_frames_salud(assembly_hands=0):
    """
    SALUD_model por sílabas con modo por palabra.
    assembly_hands:
      - 0 => auto (acepta 'single' y 'dual' según cada palabra)
      - 1 => fuerza sólo palabras 'single' (1 mano)
      - 2 => fuerza sólo palabras 'dual' (2 manos)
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

    # Hands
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

    # ---------------- Parámetros (ajustables) ----------------
    STABLE_VOTES    = 3
    VOTE_WINDOW     = 9
    STABLE_RATIO    = 0.60
    GAP_WINDOW      = 3.0
    SHOW_FINAL      = 2.0
    COOLDOWN_EXTRA  = 0.8

    # Fuzzy / anti-falsos positivos
    FEAT_WINDOW     = 12
    MIN_CAND_VOTES  = 2
    RECENT_FRAMES   = 4
    FEAT_EPS        = 0.0095
    CLUSTER_MAX_STD = 0.11
    ALLOWED_SYLS    = {
        "inyec","cion","huesos","leto","tu","ra","can","cán","laboratorio",
        "dolor de cabeza","dolordecabeza","varicela","neumonia","neumonía","cita"
    }

    # Prefijo especial HUESOS -> (HUESOS|ESQUELETO|FRACTURA)
    HUESOS_LABEL         = "huesos"
    HUESOS_PREFIX_WINDOW = 3.0
    HUESOS_TU_RA_GAP     = 2.0

    # Prefijo especial CÁN -> CÁNCER con punto (0,2) en plano [-5,5]
    CAN_LABELS           = {"can","cán"}     # acepta con o sin acento
    CAN_TARGET_CART      = (0.0, 2.0)        # (x,y) cartesiano
    CAN_TOUCH_RADIUS     = 0.9               # radio en unidades del plano
    CAN_RELEASE_MARGIN   = 0.25              # histeresis
    CAN_STICKY_LOSS_S    = 0.6               # tolerancia a microcortes (mantener punto activo)

    # Palabra de circuito con puntos — LABORATORIO
    LAB_LABELS           = {"laboratorio"}
    LAB_LEFT_POINTS      = [(0.0,-2.0), (-2.0, 2.0), (-3.0,-2.0)]
    LAB_RIGHT_POINTS     = [(2.0, 2.0), (0.0,-2.0), (3.0,-2.0)]
    LAB_TOUCH_RADIUS     = 0.9
    LAB_RELEASE_MARGIN   = 0.25
    LAB_STICKY_LOSS_S    = 1.0

    # NUEVAS PALABRAS / CONDICIONES
    DOLOR_LABELS         = {"dolor de cabeza","dolordecabeza"}
    DOLOR_ALLOWED_QS     = {0,1,2}    # Q0, Q1, Q2 (permite Q0)

    VAR_LABELS           = {"varicela"}
    VAR_STICKY_LOSS_S    = 0.6        # rearmar cuando se suelte la seña

    NEU_LABELS           = {"neumonia","neumonía"}
    NEU_ALLOWED_QS       = {0,3,4}    # Q0, Q3, Q4 (permite Q0)

    CITA_LABELS          = {"cita"}

    # Palabras "prefijo/libres" que no bloquean repeticiones (overlay libre)
    PREFIX_WORDS         = {"huesos","esqueleto","fractura","cancer","cáncer","laboratorio"}

    # Palabras por sílabas + modo por palabra
    sequences = {
        "inyeccion": {"parts": ["inyec","cion"], "mode": "single"},
    }

    # Estados por palabra (secuencias)
    pair_state = {w: {"stage":"idle","t0":0.0}
                  for w,cfg in sequences.items() if cfg.get("mode")=="dual"}
    single_state = {
        'left':  {w: {"stage":"idle","t0":0.0}
                  for w,cfg in sequences.items() if cfg.get("mode")=="single"},
        'right': {w: {"stage":"idle","t0":0.0}
                  for w,cfg in sequences.items() if cfg.get("mode")=="single"},
    }

    # --- Estado prefijo HUESOS ---
    huesos_state = {"active": False, "t0": 0.0, "tu_t0": 0.0}
    huesos_arm = False  # rearmado por flanco ascendente

    # --- Estado prefijo CÁN ---
    can_state = {"active": False, "armed": False}
    can_last_both_t = 0.0
    can_rearm_needed = False   # tras disparar, no rearmar hasta soltar la seña

    # --- Estado LABORATORIO ---
    lab_state = {"active": False, "left_remaining": [], "right_remaining": []}
    lab_last_both_t = 0.0
    lab_latch = False

    # --- Estado VARICELA (simple: ambas manos en la palabra; repetible por hold/release) ---
    var_state = {"latched": False, "last_both_t": 0.0}

    # helpers plano cartesiano (-5..5) <-> píxeles
    def _cart5_to_px(xc, yc, w, h):
        cx, cy = w // 2, h // 2
        px = int(cx + (xc / 5.0) * cx)
        py = int(cy - (yc / 5.0) * cy)  # y positivo hacia arriba
        return px, py

    def _px_to_cart5(xp, yp, w, h):
        dx, dy = _norm_offsets(xp, yp, w, h)   # dx: +derecha, dy: +abajo
        return dx * 5.0, -dy * 5.0            # y cartesiano: +arriba

    def _quad_from_tip(point, w, h):
        if point is None:
            return 0
        dx, dy = _norm_offsets(point[0], point[1], w, h)
        try:
            return _quadrant_from_tip(dx, dy, EDGE_EPS)
        except:
            if dx >= 0 and dy < 0:  return 1
            if dx <  0 and dy < 0:  return 2
            if dx <  0 and dy >= 0: return 3
            if dx >= 0 and dy >= 0: return 4
            return 0

    # Cámara
    cap = cv.VideoCapture(0)
    cap.set(cv.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv.CAP_PROP_FPS, 30)

    votes_L = deque(maxlen=VOTE_WINDOW)
    votes_R = deque(maxlen=VOTE_WINDOW)
    feats_L = deque(maxlen=FEAT_WINDOW)
    feats_R = deque(maxlen=FEAT_WINDOW)

    show_word, show_until = "", 0.0
    cooldown_until = 0.0
    blocked_word = None  # sólo bloquea palabras del diccionario (no prefijos)
    NO_BLOCK_WORDS = {"varicela"}  # no usar bloqueo global para estas

    # ---------- helpers fuzzy ----------
    def _l2(a, b):
        a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
        if a.shape != b.shape: return 1e9
        d = a - b
        return float(np.sqrt(np.dot(d, d)))

    def _cluster_center(vectors):
        if not vectors: return None, 0.0
        M = np.asarray(vectors, dtype=np.float32)
        c = np.mean(M, axis=0)
        dists = np.sqrt(np.sum((M - c) ** 2, axis=1))
        return c, float(np.std(dists))

    def _stable_or_fuzzy(votes_deque, feats_deque, current_feat):
        if current_feat is None or not feats_deque:
            return ""
        labels = list(votes_deque)
        feats  = list(feats_deque)
        filt = [(lab, f) for (lab, f) in zip(labels, feats)
                if lab in ALLOWED_SYLS and isinstance(f, (list, tuple, np.ndarray)) and len(f) == len(current_feat)]
        if not filt:
            return ""
        labs, fts = zip(*filt)
        cnts = Counter(labs)
        cand, n = cnts.most_common(1)[0]
        ratio = n / max(1, len(labels))
        if n >= STABLE_VOTES and ratio >= STABLE_RATIO:
            return cand
        if cnts[cand] >= MIN_CAND_VOTES:
            recently = cand in [x for x in list(labs)[-RECENT_FRAMES:]]
            if recently:
                cand_feats = [f for (lab, f) in zip(labs, fts) if lab == cand]
                center, stdv = _cluster_center(cand_feats)
                if center is not None and stdv <= CLUSTER_MAX_STD:
                    dcur = _l2(current_feat, center)
                    if dcur <= FEAT_EPS:
                        return cand
        return ""

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            # Ejes (guías)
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
            cur_feat_L = None
            cur_feat_R = None
            # Puntas: índice(8) y pulgar(4)
            tipL_idx = tipR_idx = None
            tipL_th  = tipR_th  = None

            if results and getattr(results, "multi_hand_landmarks", None):
                try:
                    pairs = list(zip(results.multi_hand_landmarks, results.multi_handedness))
                except Exception:
                    pairs = [(hl, None) for hl in results.multi_hand_landmarks]

                for hl, handed in pairs:
                    lm = calc_landmark_list(debug, hl)
                    debug = draw_landmarks(debug, lm)
                    feats = pre_process_landmark(lm)

                    # Clasificación
                    try:
                        cid = int(_salud_cls(feats))
                    except Exception:
                        cid = -1
                    name = id2name.get(cid, "")

                    # Lado
                    try:
                        side = (handed.classification[0].label or "").lower()
                    except Exception:
                        side = ""

                    # Índice (8) y pulgar (4)
                    try:   x8, y8 = lm[8]
                    except: x8, y8 = w//2, h//2
                    try:   x4, y4 = lm[4]
                    except: x4, y4 = w//2, h//2

                    if side == "left":
                        feats_L.append(feats); cur_feat_L = feats
                        tipL_idx = (x8, y8); tipL_th = (x4, y4)
                    elif side == "right":
                        feats_R.append(feats); cur_feat_R = feats
                        tipR_idx = (x8, y8); tipR_th = (x4, y4)

                    # Votos (si hay etiqueta)
                    if name:
                        if side == "left":
                            votes_L.append(name)
                        elif side == "right":
                            votes_R.append(name)
                        else:
                            (votes_L if len(votes_L) <= len(votes_R) else votes_R).append(name)

                    tag = f"{side.capitalize()}: {(name or '—').upper()}"
                    cv.putText(debug, tag, (10, row_y), cv.FONT_HERSHEY_SIMPLEX, 0.65,
                               (220,255,220) if name else (180,180,180), 2, cv.LINE_AA)
                    row_y += 24

            # Etiquetas finales por mano (estable o fuzzy)
            currL = _stable_or_fuzzy(votes_L, feats_L, cur_feat_L)
            currR = _stable_or_fuzzy(votes_R, feats_R, cur_feat_R)

            # Quadrants (por índice; si no hay, pulgar)
            qL = _quad_from_tip(tipL_idx if tipL_idx is not None else tipL_th, w, h)
            qR = _quad_from_tip(tipR_idx if tipR_idx is not None else tipR_th, w, h)

            # combinación por palabra (secuencias 1-mano)
            fired = None
            fired_source = None
            fired_cfg = None

            for word, cfg in sequences.items():
                parts = cfg.get("parts", [])
                if len(parts) != 2:
                    continue
                p1, p2 = parts[0].lower(), parts[1].lower()
                mode = (cfg.get("mode") or "dual").lower()

                if assembly_hands == 1 and mode != "single":
                    continue
                if assembly_hands == 2 and mode != "dual":
                    continue

                if mode == "single":
                    # LEFT
                    stL = single_state['left'][word]
                    if currL == p1 and stL["stage"] != "p1_locked":
                        stL["stage"], stL["t0"] = "p1_locked", now
                    elif stL["stage"] == "p1_locked":
                        if currL == p2 and (now - stL["t0"]) <= GAP_WINDOW:
                            fired, fired_source, fired_cfg = word, 'left', cfg
                            stL["stage"], stL["t0"] = "idle", 0.0
                            break
                        if (now - stL["t0"]) > GAP_WINDOW and currL not in (p1, p2):
                            stL["stage"], stL["t0"] = "idle", 0.0
                    # RIGHT
                    if fired is None:
                        stR = single_state['right'][word]
                        if currR == p1 and stR["stage"] != "p1_locked":
                            stR["stage"], stR["t0"] = "p1_locked", now
                        elif stR["stage"] == "p1_locked":
                            if currR == p2 and (now - stR["t0"]) <= GAP_WINDOW:
                                fired, fired_source, fired_cfg = word, 'right', cfg
                                stR["stage"], stR["t0"] = "idle", 0.0
                                break
                            if (now - stR["t0"]) > GAP_WINDOW and currR not in (p1, p2):
                                stR["stage"], stR["t0"] = "idle", 0.0

            # ===== CÁN (punto en (0,2); índice o pulgar; sin repetición hasta rearmar) =====
            both_can = (currL in CAN_LABELS and currR in CAN_LABELS)

            if both_can:
                can_last_both_t = now
                if not can_state["active"] and not can_rearm_needed:
                    can_state["active"] = True
                    # armar sólo si NO estamos ya tocando el punto
                    def _min_dists_to_can():
                        px, py = _cart5_to_px(CAN_TARGET_CART[0], CAN_TARGET_CART[1], w, h)
                        radius_px = max(12, int(min(w, h) * 0.07))
                        tips = [tipL_idx, tipL_th, tipR_idx, tipR_th]
                        ds_cart, ds_px = [], []
                        for t in tips:
                            if t is None: continue
                            xC, yC = _px_to_cart5(t[0], t[1], w, h)
                            ds_cart.append(float(np.hypot(xC - CAN_TARGET_CART[0], yC - CAN_TARGET_CART[1])))
                            ds_px.append(float(np.hypot(t[0] - px, t[1] - py)))
                        d_cart = min(ds_cart) if ds_cart else 1e9
                        d_px   = min(ds_px)   if ds_px   else 1e9
                        return d_cart, d_px, radius_px
                    d_cart, d_px, radius_px = _min_dists_to_can()
                    can_state["armed"] = not ( (d_cart <= CAN_TOUCH_RADIUS) or (d_px <= radius_px) )
            else:
                # si soltaste la seña, permite rearmar todo
                if (can_state["active"] or can_rearm_needed) and (now - can_last_both_t) > CAN_STICKY_LOSS_S:
                    can_state["active"] = False
                    can_state["armed"]  = False
                    can_rearm_needed    = False

            if can_state["active"]:
                # dibuja el punto
                px, py = _cart5_to_px(CAN_TARGET_CART[0], CAN_TARGET_CART[1], w, h)
                cv.circle(debug, (px, py), 8, (0, 220, 255), -1)
                cv.circle(debug, (px, py), 12, (0, 110, 150), 2)

                # distancias mínimas (índice o pulgar)
                def _min_dists():
                    tips = [tipL_idx, tipL_th, tipR_idx, tipR_th]
                    ds_cart, ds_px = [], []
                    for t in tips:
                        if t is None: continue
                        xC, yC = _px_to_cart5(t[0], t[1], w, h)
                        ds_cart.append(float(np.hypot(xC - CAN_TARGET_CART[0], yC - CAN_TARGET_CART[1])))
                        ds_px.append(float(np.hypot(t[0] - px, t[1] - py)))
                    d_cart = min(ds_cart) if ds_cart else 1e9
                    d_px   = min(ds_px)   if ds_px   else 1e9
                    return d_cart, d_px

                d_cart, d_px = _min_dists()
                radius_px = max(12, int(min(w, h) * 0.07))
                release_cart = CAN_TOUCH_RADIUS + CAN_RELEASE_MARGIN

                # armar cuando se sale del radio
                if not can_state["armed"]:
                    if (d_cart > release_cart) and (d_px > radius_px):
                        can_state["armed"] = True

                # disparo: sólo si está armado y toca el punto
                if can_state["armed"] and ((d_cart <= CAN_TOUCH_RADIUS) or (d_px <= radius_px)):
                    fired = "cancer"; fired_source = 'both'; fired_cfg = None
                    # desactivar y exigir soltar la seña para rearmar en la siguiente vez
                    can_state["active"] = False
                    can_state["armed"]  = False
                    can_rearm_needed    = True

            # ===== LABORATORIO (3 puntos por mano; índice o pulgar) =====
            both_lab = (currL in LAB_LABELS and currR in LAB_LABELS)

            if both_lab:
                lab_last_both_t = now
                if not lab_state["active"]:
                    lab_state["active"] = True
                    lab_latch = False
                    lab_state["left_remaining"]  = list(LAB_LEFT_POINTS)
                    lab_state["right_remaining"] = list(LAB_RIGHT_POINTS)
            else:
                if lab_state["active"] and (now - lab_last_both_t) > LAB_STICKY_LOSS_S:
                    lab_state["active"] = False
                    lab_state["left_remaining"]  = []
                    lab_state["right_remaining"] = []
                    lab_latch = False

            if lab_state["active"]:
                def _touch_any(points_list, tips):
                    if not points_list or not tips: return False
                    radius_px = max(12, int(min(w, h) * 0.07))
                    for i, (tx, ty) in enumerate(points_list):
                        min_d_cart, min_d_px = 1e9, 1e9
                        for t in tips:
                            if t is None: continue
                            xC, yC = _px_to_cart5(t[0], t[1], w, h)
                            min_d_cart = min(min_d_cart, float(np.hypot(xC - tx, yC - ty)))
                            pxp, pyp = _cart5_to_px(tx, ty, w, h)
                            min_d_px = min(min_d_px, float(np.hypot(t[0] - pxp, t[1] - pyp)))
                        if (min_d_cart <= LAB_TOUCH_RADIUS) or (min_d_px <= radius_px):
                            points_list.pop(i)
                            return True
                    return False

                # dibujar puntos restantes (izquierda cian, derecha magenta)
                for (tx, ty) in lab_state["left_remaining"]:
                    px, py = _cart5_to_px(tx, ty, w, h)
                    cv.circle(debug, (px, py), 9, (255, 255, 0), -1)
                    cv.circle(debug, (px, py), 13, (120, 180, 180), 2)
                for (tx, ty) in lab_state["right_remaining"]:
                    px, py = _cart5_to_px(tx, ty, w, h)
                    cv.circle(debug, (px, py), 9, (255, 0, 255), -1)
                    cv.circle(debug, (px, py), 13, (160, 90, 160), 2)

                _touch_any(lab_state["left_remaining"],  [tipL_idx, tipL_th])
                _touch_any(lab_state["right_remaining"], [tipR_idx, tipR_th])

                if not lab_state["left_remaining"] and not lab_state["right_remaining"] and not lab_latch:
                    fired, fired_source, fired_cfg = "laboratorio", 'both', None
                    lab_latch = True
                    lab_state["active"] = False

            # ===== DOLOR DE CABEZA (Q0/Q1/Q2) =====
            if fired is None:
                if (currL in DOLOR_LABELS and currR in DOLOR_LABELS) and (qL in DOLOR_ALLOWED_QS and qR in DOLOR_ALLOWED_QS):
                    fired, fired_source, fired_cfg = "dolor de cabeza", 'both', None

            # ===== VARICELA (sin líneas: sólo ambas manos en la palabra; repetible por hold/release) =====
            if fired is None:
                both_var = (currL in VAR_LABELS and currR in VAR_LABELS)
                if both_var:
                    var_state["last_both_t"] = now
                    if not var_state["latched"]:
                        fired, fired_source, fired_cfg = "varicela", 'both', None
                        var_state["latched"] = True
                else:
                    if var_state["latched"] and (now - var_state["last_both_t"]) > VAR_STICKY_LOSS_S:
                        var_state["latched"] = False  # rearma para permitir nueva detección

            # ===== NEUMONIA (Q0/Q3/Q4) =====
            if fired is None:
                if (currL in NEU_LABELS and currR in NEU_LABELS) and (qL in NEU_ALLOWED_QS and qR in NEU_ALLOWED_QS):
                    fired, fired_source, fired_cfg = "neumonia", 'both', None

            # ===== CITA (ambas manos; sin cuadrantes) =====
            if fired is None:
                if (currL in CITA_LABELS and currR in CITA_LABELS):
                    fired, fired_source, fired_cfg = "cita", 'both', None

            # ===== HUESOS (si NO se disparó algo antes) =====
            if fired is None:
                both_huesos = (currL == HUESOS_LABEL and currR == HUESOS_LABEL)
                if both_huesos and (not huesos_state["active"]) and (huesos_arm is False):
                    huesos_state.update({"active": True, "t0": now, "tu_t0": 0.0})
                    huesos_arm = True
                if not both_huesos and huesos_arm is True and (not huesos_state["active"]):
                    huesos_arm = False

                if huesos_state["active"]:
                    if (currL == "leto") or (currR == "leto"):
                        fired, fired_source, fired_cfg = "esqueleto", 'both', None
                        huesos_state.update({"active": False, "t0": 0.0, "tu_t0": 0.0})
                    else:
                        if ((currL == "tu") or (currR == "tu")) and huesos_state["tu_t0"] == 0.0:
                            huesos_state["tu_t0"] = now
                        if huesos_state["tu_t0"] > 0.0 and ((currL == "ra") or (currR == "ra")):
                            if (now - huesos_state["tu_t0"]) <= HUESOS_TU_RA_GAP:
                                fired, fired_source, fired_cfg = "fractura", 'both', None
                                huesos_state.update({"active": False, "t0": 0.0, "tu_t0": 0.0})
                            else:
                                huesos_state["tu_t0"] = 0.0
                    if fired is None and huesos_state["active"]:
                        if (now - huesos_state["t0"]) >= HUESOS_PREFIX_WINDOW:
                            fired, fired_source, fired_cfg = HUESOS_LABEL, 'both', None
                            huesos_state.update({"active": False, "t0": 0.0, "tu_t0": 0.0})

            # ===== latch/cooldown y overlay =====
            if fired:
                is_prefix = fired in PREFIX_WORDS
                show_text = "CANCER" if fired in {"cancer","cáncer"} else fired.upper()
                if is_prefix or (fired in NO_BLOCK_WORDS) or ((now >= cooldown_until) and (blocked_word is None or blocked_word != fired)):
                    show_word = show_text
                    show_until = now + SHOW_FINAL
                    cooldown_until = now + SHOW_FINAL + COOLDOWN_EXTRA
                    votes_L.clear(); votes_R.clear()
                    if not is_prefix and fired not in NO_BLOCK_WORDS:
                        blocked_word = fired
                    # cancelar estados activos de circuitos si aplica
                    huesos_state.update({"active": False, "t0": 0.0, "tu_t0": 0.0})
                    # CÁN ya se controla con can_rearm_needed; no forzamos nada aquí
                    # LAB y VAR no se fuerzan aquí; VAR se maneja con var_state.latched

            # liberar bloqueo cuando ya no estamos en ninguna sílaba de la palabra (sólo diccionario)
            if blocked_word:
                cfg = sequences.get(blocked_word)
                parts = (cfg or {}).get("parts", [])
                if parts and (currL not in parts) and (currR not in parts):
                    blocked_word = None

            mode_map = {0: "auto (1 y 2 manos)", 1: "solo 1 mano", 2: "solo 2 manos"}
            cv.putText(debug, f"SALUD_model — {mode_map.get(assembly_hands, 'auto')}", (10, h - 18),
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
