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
import re, unicodedata

from flask import Blueprint, render_template, Response, session, redirect, url_for, jsonify, request
from model import KeyPointClassifier
from cv_utils import (
    calc_landmark_list, pre_process_landmark, draw_landmarks
)
from basededatos import get_connection
# antes: def _auto_guardar_lv3_salud(score_value: float):
from typing import Optional, Dict

def _slugify_video_name(name: str) -> str:
    """
    Convierte 'Dolor de cabeza' -> 'dolor_de_cabeza' (sin acentos/espacios raros)
    para mapear al archivo MP4 en /static/video_salud/<slug>.mp4
    """
    s = (name or '').strip().lower()
    s = unicodedata.normalize('NFD', s)
    s = ''.join(ch for ch in s if unicodedata.category(ch) != 'Mn')  # sin acentos
    s = s.replace('ñ', 'n')
    s = re.sub(r'[^a-z0-9]+', '_', s)
    s = re.sub(r'_+', '_', s).strip('_')
    return s

def _auto_guardar_lv3_salud(score_value: float, user: Optional[Dict]=None):
    """
    Guarda (usuario_id, nombre, apellido, puntaje) en registros_salud.
    Se llama SOLO al terminar el nivel 3 (Avanzado).
    """
    try:
        u = user or session.get('usuario') or {}  # usa snapshot si viene, si no, session
        nombre   = (u.get('nombre') or '').strip()
        apellido = (u.get('apellido') or '').strip()
        uid      = u.get('id', None)

        if not (nombre and apellido):
            return False, "Faltan nombre/apellido del usuario"

        puntaje_int = int(round(float(score_value)))

        conn = get_connection()
        with conn.cursor() as c:
            if uid is not None:
                c.execute("""
                    INSERT INTO registros_salud (usuario_id, nombre, apellido, puntaje)
                    VALUES (%s, %s, %s, %s)
                """, (uid, nombre, apellido, puntaje_int))
            else:
                c.execute("""
                    INSERT INTO registros_salud (nombre, apellido, puntaje)
                    VALUES (%s, %s, %s)
                """, (nombre, apellido, puntaje_int))
            conn.commit()
        try: conn.close()
        except: pass
        return True, None
    except Exception as e:
        return False, str(e)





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
    try:
        lvl = int(salud_level)
    except Exception:
        lvl = 1
    if lvl == 2:
        # Página de Intermedio (video + completar)
        return render_template('salud_intermedio.html')
    # Visualización con niveles (la nueva que te pasé). 
    # Si quieres seguir usando tu "salud.html", cambia el nombre abajo.
    return render_template('salud.html')

from flask import stream_with_context

@salud_bp.route('/video_salud')
@login_required
@role_required('estudiante')
def video_salud():
    raw = (request.args.get('hands') or request.args.get('h') or 'auto').strip().lower()
    hands_mode = 1 if raw in ('1','one') else (2 if raw in ('2','two') else 0)

    u = session.get('usuario') or {}
    user_snapshot = {
        "id": u.get('id'),
        "nombre": (u.get('nombre') or '').strip(),
        "apellido": (u.get('apellido') or '').strip(),
    }
    return Response(
        stream_with_context(gen_frames_salud(assembly_hands=hands_mode, user=user_snapshot)),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


    # snapshot de usuario (no dependas de session dentro del generador)
    u = session.get('usuario') or {}
    user_snapshot = {
        "id": u.get('id'),
        "nombre": (u.get('nombre') or '').strip(),
        "apellido": (u.get('apellido') or '').strip(),
    }

    return Response(
        stream_with_context(gen_frames_salud(assembly_hands=hands_mode, user=user_snapshot)),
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

def gen_frames_salud(assembly_hands=0, user=None):  # <<< recibe snapshot de usuario
    """
    SALUD_model por sílabas con modo por palabra + NIVELES:
      1=Basico (orden fijo, refs ON)
      2=Intermedio (aleatorio, refs ON)
      3=Avanzado (aleatorio, refs OFF, '¿Listo?', 5s/palabra)
    assembly_hands:
      - 0 => auto (acepta 'single' y 'dual' según cada palabra)
      - 1 => fuerza sólo palabras 'single' (1 mano)
      - 2 => fuerza sólo palabras 'dual' (2 manos)
    """
    import random
    global _hands, _salud_cls

    # ====== Estado de niveles (auto-init si no existe) ======
    global salud_level, lv3_ready_flag_salud, salud_state
    try:
        _ = salud_level
    except NameError:
        salud_level = 1
    try:
        _ = lv3_ready_flag_salud
    except NameError:
        lv3_ready_flag_salud = False
    try:
        _ = salud_state
    except NameError:
        salud_state = {
            "level": int(salud_level), "idx": 0, "total": 0, "current": "",
            "level_done": False, "show_refs": True,
            "waiting_ready": False, "left": None, "score": None,
        }

    # ====== Labels ======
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

    # ====== Hands ======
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

    # ---------------- Parámetros (tus originales) ----------------
    STABLE_VOTES    = 3
    VOTE_WINDOW     = 9
    STABLE_RATIO    = 0.60
    GAP_WINDOW      = 3.0
    SHOW_FINAL      = 2.0
    COOLDOWN_EXTRA  = 0.8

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

    # CÁN -> CÁNCER (punto)
    CAN_LABELS           = {"can","cán"}
    CAN_TARGET_CART      = (0.0, 2.0)
    CAN_TOUCH_RADIUS     = 0.9
    CAN_RELEASE_MARGIN   = 0.25
    CAN_STICKY_LOSS_S    = 0.6

    # LABORATORIO (circuito por manos)
    LAB_LABELS           = {"laboratorio"}
    LAB_LEFT_POINTS      = [(0.0,-2.0), (-2.0, 2.0), (-3.0,-2.0)]
    LAB_RIGHT_POINTS     = [(2.0, 2.0), (0.0,-2.0), (3.0,-2.0)]
    LAB_TOUCH_RADIUS     = 0.9
    LAB_RELEASE_MARGIN   = 0.25
    LAB_STICKY_LOSS_S    = 1.0

    # NUEVAS PALABRAS / CONDICIONES
    DOLOR_LABELS         = {"dolor de cabeza","dolordecabeza"}
    DOLOR_ALLOWED_QS     = {0,1,2}
    VAR_LABELS           = {"varicela"}
    VAR_STICKY_LOSS_S    = 0.6
    NEU_LABELS           = {"neumonia","neumonía"}
    NEU_ALLOWED_QS       = {0,3,4}
    CITA_LABELS          = {"cita"}

    PREFIX_WORDS         = {"huesos","esqueleto","fractura","cancer","cáncer","laboratorio"}

    # Secuencias por sílabas
    sequences = {
        "inyeccion": {"parts": ["inyec","cion"], "mode": "single"},
    }

    pair_state = {w: {"stage":"idle","t0":0.0}
                  for w,cfg in sequences.items() if cfg.get("mode")=="dual"}
    single_state = {
        'left':  {w: {"stage":"idle","t0":0.0}
                  for w,cfg in sequences.items() if cfg.get("mode")=="single"},
        'right': {w: {"stage":"idle","t0":0.0}
                  for w,cfg in sequences.items() if cfg.get("mode")=="single"},
    }

    # Estados de prefijos/circuitos
    huesos_state = {"active": False, "t0": 0.0, "tu_t0": 0.0}
    huesos_arm = False
    can_state = {"active": False, "armed": False}
    can_last_both_t = 0.0
    can_rearm_needed = False
    lab_state = {"active": False, "left_remaining": [], "right_remaining": []}
    lab_last_both_t = 0.0
    lab_latch = False
    var_state = {"latched": False, "last_both_t": 0.0}

    # ====== Objetivos del curso SALUD para NIVELES ======
    objetivo_lista = []
    if "inyeccion" in sequences: objetivo_lista.append("inyeccion")
    objetivo_lista += ["varicela","neumonia","cita","dolor de cabeza",
                       "cancer","laboratorio","huesos","esqueleto","fractura"]

    # ====== Helpers de plano/cartesiano y cuadrantes ======
    EDGE_EPS = 0.04
    def _norm_offsets(x, y, w, h):
        cx, cy = w / 2.0, h / 2.0
        dx = (x - cx) / float(w)
        dy = -(y - cy) / float(h)
        return dx, dy
    def _quadrant_from_tip(dx, dy, eps=EDGE_EPS):
        if abs(dx) < eps or abs(dy) < eps: return 0
        if dx >  eps and dy >  eps: return 1
        if dx < -eps and dy >  eps: return 2
        if dx < -eps and dy < -eps: return 3
        if dx >  eps and dy < -eps: return 4
        return 0

    def _cart5_to_px(xc, yc, w, h):
        cx, cy = w // 2, h // 2
        px = int(cx + (xc / 5.0) * cx)
        py = int(cy - (yc / 5.0) * cy)
        return px, py
    def _px_to_cart5(xp, yp, w, h):
        dx, dy = _norm_offsets(xp, yp, w, h)
        return dx * 5.0, -dy * 5.0
    def _quad_from_tip(point, w, h):
        if point is None: return 0
        dx, dy = _norm_offsets(point[0], point[1], w, h)
        try:
            return _quadrant_from_tip(dx, dy, EDGE_EPS)
        except:
            if dx >= 0 and dy < 0:  return 1
            if dx <  0 and dy < 0:  return 2
            if dx <  0 and dy >= 0: return 3
            if dx >= 0 and dy >= 0: return 4
            return 0

    # ====== Cámara ======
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
    blocked_word = None
    NO_BLOCK_WORDS = {"varicela"}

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
        if current_feat is None or not feats_deque: return ""
        labels = list(votes_deque); feats = list(feats_deque)
        filt = [(lab, f) for (lab, f) in zip(labels, feats)
                if lab in ALLOWED_SYLS and isinstance(f, (list, tuple, np.ndarray)) and len(f) == len(current_feat)]
        if not filt: return ""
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

    # ====== Niveles: configuración y UI ======
    HOLD_SEC = 1.0
    LV3_PER_WORD_SEC = 15.0

    def draw_header(img, w, lvl: int):
        txt = {1:"Nivel BASICO", 2:"Nivel INTERMEDIO", 3:"Nivel AVANZADO (examen)"}[lvl]
        cv.putText(img, f"Salud — {txt}", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        cv.line(img, (10, 36), (w-10, 36), (100,100,100), 1)
    def draw_progress(img, i_curr, total):
        cv.putText(img, f"Progreso: {i_curr}/{total}", (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,200), 2)
    def draw_target(img, name):
        cv.putText(img, f"Objetivo: {name.upper()}", (10, 95),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

    try:
        _level = int(salud_level)
    except Exception:
        _level = 1

    seq_names=[]; show_refs=True; timed_mode=False
    i_curr=0; holding=False; hold_t0=0.0; done=False
    score=100.0; penalty=0.0; per_item_t0=0.0
    waiting_start_lv3=False
    finished_and_saved=False  # evita doble guardado

    def configure_level():
        nonlocal seq_names, show_refs, timed_mode
        nonlocal i_curr, holding, hold_t0, done
        nonlocal score, penalty, per_item_t0, waiting_start_lv3
        nonlocal finished_and_saved

        if _level == 1:
            seq_names = list(objetivo_lista); show_refs=True;  timed_mode=False
        elif _level == 2:
            seq_names = list(objetivo_lista); random.shuffle(seq_names); show_refs=True;  timed_mode=False
        else:
            seq_names = list(objetivo_lista); random.shuffle(seq_names); show_refs=False; timed_mode=True

        i_curr=0; holding=False; hold_t0=0.0; done=False
        score=100.0; penalty=(100.0/max(1,len(seq_names)))
        per_item_t0=0.0
        waiting_start_lv3 = timed_mode and (not bool(lv3_ready_flag_salud))
        finished_and_saved = False

        salud_state.update({
            "level": _level, "idx": 0, "total": len(seq_names),
            "current": (seq_names[0] if seq_names else ""), "level_done": False,
            "show_refs": show_refs, "waiting_ready": waiting_start_lv3,
            "left": (LV3_PER_WORD_SEC if timed_mode else None),
            "score": (float(score) if timed_mode else None),
            "video_ref": (_slugify_video_name(seq_names[0]) if (show_refs and seq_names) else None),  # <-- NUEVO
        })


    configure_level()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            # Cambio de nivel en caliente
            try:
                new_level = int(salud_level)
            except Exception:
                new_level = _level
            if new_level != _level:
                _level = new_level
                configure_level()
                cv.putText(debug, f"Cambiado a nivel {_level}", (10, h-20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,0), 2)

            # Guías (cuadrantes)
            cx, cy = w//2, h//2
            cv.line(debug, (cx, 0), (cx, h), (70,70,70), 1)
            cv.line(debug, (0, cy), (w, cy), (70,70,70), 1)
            cv.putText(debug, "Q2", (10, 22),     cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2)
            cv.putText(debug, "Q1", (w-60, 22),   cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2)
            cv.putText(debug, "Q3", (10, h-10),   cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2)
            cv.putText(debug, "Q4", (w-60, h-10), cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2)

            # Header/progreso
            draw_header(debug, w, _level)
            draw_progress(debug, i_curr, len(seq_names))

            # ¿Nivel terminado?
            if i_curr >= len(seq_names) or done:
                done = True
                msg = ("Nivel completado. Pulsa 'Siguiente nivel' en la página."
                       if _level in (1,2) else f"Examen terminado. Puntaje: {round(score,1)}")
                (tw, th), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                cv.putText(debug, msg, ((w - tw)//2, h//2),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

                # --- AUTOGUARDADO SOLO EN NIVEL 3 ---
                if _level == 3 and not finished_and_saved:
                    try:
                        ok_s, err = _auto_guardar_lv3_salud(score, user=user)  # <<< usa snapshot
                    except Exception as e:
                        ok_s, err = False, str(e)
                    finished_and_saved = True
                    # reset del “¿Listo?” para siguientes intentos
                    try:
                        lv3_ready_flag_salud = False
                    except Exception:
                        pass
                    info = "Resultados guardados ✓" if ok_s else f"No se pudo guardar: {err}"
                    cv.putText(debug, info, (10, h-20), cv.FONT_HERSHEY_SIMPLEX, 0.7,
                               (0,255,0) if ok_s else (0,0,255), 2)
                    print(f"[SALUD] Guardado LV3 -> ok={ok_s} err={err}")  # <<< log servidor

                    salud_state.update({
                        "level": _level, "idx": len(seq_names), "total": len(seq_names),
                        "current": "", "level_done": True, "show_refs": show_refs,
                        "waiting_ready": False, "left": 0.0 if _level==3 else None,
                        "score": float(score) if _level==3 else None,
                        "video_ref": None,   # <-- NUEVO
                    })

                _, buffer = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(0.002)
                continue

            # L3: esperar “¿Listo?”
            waiting_now = ( _level==3 and bool(timed_mode) and not bool(lv3_ready_flag_salud) )
            if waiting_now:
                draw_target(debug, seq_names[i_curr])
                cv.putText(debug, "AVANZADO: Pulsa '¿Listo?' para comenzar.",
                           (10, 135), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)
                salud_state.update({
                    "level": _level, "idx": i_curr, "total": len(seq_names),
                    "current": seq_names[i_curr], "level_done": False, "show_refs": show_refs,
                    "waiting_ready": True, "left": LV3_PER_WORD_SEC, "score": float(score),
                    "video_ref": (_slugify_video_name(seq_names[i_curr]) if show_refs else None),  # <-- NUEVO
                })
                _, buffer = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(0.002)
                continue
            else:
                # si acaba de transicionar a listo, arrancar cronómetro
                if _level==3 and timed_mode and (per_item_t0 == 0.0):
                    per_item_t0 = time.time()

            # ======= MediaPipe + clasificación =======
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB); rgb.flags.writeable = False
            results = hands.process(rgb); rgb.flags.writeable = True

            now = time.time()
            row_y = 30
            currL = currR = ""
            cur_feat_L = None
            cur_feat_R = None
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

                    try:
                        cid = int(_salud_cls(feats))
                    except Exception:
                        cid = -1
                    name = id2name.get(cid, "")

                    try:
                        side = (handed.classification[0].label or "").lower()
                    except Exception:
                        side = ""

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

                    if name:
                        if side == "left":   votes_L.append(name)
                        elif side == "right": votes_R.append(name)
                        else:
                            (votes_L if len(votes_L) <= len(votes_R) else votes_R).append(name)

                    tag = f"{side.capitalize()}: {(name or '—').upper()}"
                    cv.putText(debug, tag, (10, row_y), cv.FONT_HERSHEY_SIMPLEX, 0.65,
                               (220,255,220) if name else (180,180,180), 2, cv.LINE_AA)
                    row_y += 24

            currL = _stable_or_fuzzy(votes_L, feats_L, cur_feat_L)
            currR = _stable_or_fuzzy(votes_R, feats_R, cur_feat_R)

            qL = _quad_from_tip(tipL_idx if tipL_idx is not None else tipL_th, w, h)
            qR = _quad_from_tip(tipR_idx if tipR_idx is not None else tipR_th, w, h)

            # ====== Combinador por palabra ======
            fired = None; fired_source = None; fired_cfg = None

            # Secuencias 1 mano (inyeccion)
            for word, cfg in sequences.items():
                parts = cfg.get("parts", [])
                if len(parts) != 2: continue
                p1, p2 = parts[0].lower(), parts[1].lower()
                mode = (cfg.get("mode") or "dual").lower()

                if assembly_hands == 1 and mode != "single": continue
                if assembly_hands == 2 and mode != "dual": continue

                if mode == "single":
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

            # CÁNCER (prefijo + punto)
            both_can = (currL in CAN_LABELS and currR in CAN_LABELS)
            if both_can:
                can_last_both_t = now
                if not can_state["active"] and not can_rearm_needed:
                    can_state["active"] = True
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
                if (can_state["active"] or can_rearm_needed) and (now - can_last_both_t) > CAN_STICKY_LOSS_S:
                    can_state["active"] = False
                    can_state["armed"]  = False
                    can_rearm_needed    = False

            if can_state["active"]:
                px, py = _cart5_to_px(CAN_TARGET_CART[0], CAN_TARGET_CART[1], w, h)
                cv.circle(debug, (px, py), 8, (0, 220, 255), -1)
                cv.circle(debug, (px, py), 12, (0, 110, 150), 2)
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
                if not can_state["armed"]:
                    if (d_cart > release_cart) and (d_px > radius_px):
                        can_state["armed"] = True
                if can_state["armed"] and ((d_cart <= CAN_TOUCH_RADIUS) or (d_px <= radius_px)):
                    fired = "cancer"; fired_source = 'both'; fired_cfg = None
                    can_state["active"] = False
                    can_state["armed"]  = False
                    can_rearm_needed    = True

            # LABORATORIO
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

            # DOLOR de cabeza (Q0/Q1/Q2)
            if fired is None:
                if (currL in DOLOR_LABELS and currR in DOLOR_LABELS) and (qL in DOLOR_ALLOWED_QS and qR in DOLOR_ALLOWED_QS):
                    fired, fired_source, fired_cfg = "dolor de cabeza", 'both', None

            # VARICELA (ambas manos, repetible por hold/release)
            if fired is None:
                both_var = (currL in VAR_LABELS and currR in VAR_LABELS)
                if both_var:
                    var_state["last_both_t"] = now
                    if not var_state["latched"]:
                        fired, fired_source, fired_cfg = "varicela", 'both', None
                        var_state["latched"] = True
                else:
                    if var_state["latched"] and (now - var_state["last_both_t"]) > VAR_STICKY_LOSS_S:
                        var_state["latched"] = False

            # NEUMONIA (Q0/Q3/Q4)
            if fired is None:
                if (currL in NEU_LABELS and currR in NEU_LABELS) and (qL in NEU_ALLOWED_QS and qR in NEU_ALLOWED_QS):
                    fired, fired_source, fired_cfg = "neumonia", 'both', None

            # CITA (ambas manos)
            if fired is None:
                if (currL in CITA_LABELS and currR in CITA_LABELS):
                    fired, fired_source, fired_cfg = "cita", 'both', None

            # HUESOS → (huesos/esqueleto/fractura)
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
                    huesos_state.update({"active": False, "t0": 0.0, "tu_t0": 0.0})

            if blocked_word:
                cfg = sequences.get(blocked_word)
                parts = (cfg or {}).get("parts", [])
                if parts and (currL not in parts) and (currR not in parts):
                    blocked_word = None

            # ====== LÓGICA DE NIVEL: objetivo, hold, tiempo ======
            objetivo_name = seq_names[i_curr]
            draw_target(debug, objetivo_name)

            active_overlay_ok = (show_word or "").strip().lower() == objetivo_name.strip().lower()
            correct_now = active_overlay_ok and (now <= show_until)

            if correct_now:
                if not holding:
                    holding = True; hold_t0 = now
                held = now - hold_t0
            else:
                holding = False; held = 0.0

            if holding:
                frac = min(1.0, held / HOLD_SEC)
                cv.putText(debug, f"Sosteniendo correcto: {held:0.1f}s",
                           (10, 165), cv.FONT_HERSHEY_SIMPLEX, 0.85, (40,220,40), 2)
                cv.rectangle(debug, (10, 175), (10 + int(300*frac), 195), (40,220,40), -1)
                cv.rectangle(debug, (10, 175), (310, 195), (100,100,100), 1)

            left_val = None
            if _level == 3:
                if per_item_t0 == 0.0:
                    per_item_t0 = time.time()
                elapsed = now - per_item_t0
                left = max(0.0, LV3_PER_WORD_SEC - elapsed)
                left_val = left
                cv.putText(debug, f"Tiempo: {left:0.1f}s", (10, 135),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)

                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; holding=False; hold_t0=0.0; per_item_t0=time.time()
                elif elapsed >= LV3_PER_WORD_SEC:
                    score = max(0.0, score - (100.0/max(1,len(seq_names))))
                    i_curr += 1; holding=False; hold_t0=0.0; per_item_t0=time.time()
            else:
                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; holding=False; hold_t0=0.0

            # Estado expuesto a front
            salud_state.update({
                "level": _level,
                "idx": i_curr,
                "total": len(seq_names),
                "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                "level_done": (i_curr >= len(seq_names)),
                "show_refs": (_level in (1,2)),
                "waiting_ready": False,
                "left": (float(left_val) if _level==3 else None),
                "score": (float(score) if _level==3 else None),
                "video_ref": (_slugify_video_name(seq_names[i_curr]) if (i_curr < len(seq_names) and _level in (1,2)) else None),  # <-- NUEVO
            })

            # ---- UI extra: modo manos ----
            mode_map = {0: "auto (1 y 2 manos)", 1: "solo 1 mano", 2: "solo 2 manos"}
            cv.putText(debug, f"SALUD_model — {mode_map.get(assembly_hands, 'auto')}", (10, h - 18),
                       cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv.LINE_AA)

            # Overlay de palabra detectada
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


# ----- Estado SALUD (niveles) -----
salud_level = 1          # 1=Básico, 2=Intermedio, 3=Avanzado
lv3_ready_flag_salud = False
salud_state = {
    "level": 1, "idx": 0, "total": 0, "current": "",
    "level_done": False, "show_refs": True,
    "waiting_ready": False, "left": None, "score": None,
}


from flask import jsonify, request  # si no lo tenías ya

@salud_bp.route('/salud/next_level', methods=['POST'])
@login_required
@role_required('estudiante')
def salud_next_level():
    global salud_level
    salud_level = 1 if salud_level >= 3 else (salud_level + 1)
    return ('', 204)

@salud_bp.route('/salud/ready', methods=['POST'])
@login_required
@role_required('estudiante')
def salud_ready():
    global lv3_ready_flag_salud
    lv3_ready_flag_salud = True
    return ('', 204)

@salud_bp.route('/estado_salud')
@login_required
def estado_salud():
    default = {
        "level": int(salud_level), "idx": 0, "total": 0, "current": "",
        "level_done": False, "show_refs": True,
        "waiting_ready": False, "left": None, "score": None,
        "video_ref": None,                     # <-- NUEVO
    }
    st = dict(default); st.update(salud_state or {})
    return jsonify(st)

# ---------- CRUD SALUD ----------
@salud_bp.route('/salud/list')
@login_required
@role_required('docente','estudiante')
def salud_list():
    # Determinar si el usuario logueado es docente (para botones)
    u = session.get('usuario') or {}
    rol = (u.get('rol') or '').strip().lower()
    es_docente = (rol == 'docente')

    conn = get_connection()
    with conn.cursor() as c:
        c.execute("""
            SELECT id, nombre, apellido, puntaje, fecha
            FROM registros_salud
            ORDER BY fecha DESC
        """)
        rows = c.fetchall()
        cols = [d[0] for d in (c.description or [])]
    if rows and not isinstance(rows[0], dict):
        registros = [dict(zip(cols, r)) for r in rows]
    else:
        registros = rows or []
    return render_template('crud_salud_list.html', registros=registros, es_docente=es_docente)

@salud_bp.route('/salud/new', methods=['GET','POST'])
@login_required
@role_required('docente')
def salud_new():
    if request.method == 'POST':
        nombre   = (request.form.get('nombre') or '').strip()
        apellido = (request.form.get('apellido') or '').strip()
        puntaje  = int(request.form.get('puntaje') or 0)
        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""
                INSERT INTO registros_salud (nombre, apellido, puntaje)
                VALUES (%s, %s, %s)
            """, (nombre, apellido, puntaje))
            conn.commit()
        return redirect(url_for('salud.salud_list'))
    return render_template('crud_salud_form.html', registro=None)

@salud_bp.route('/salud/<int:rid>/edit', methods=['GET','POST'])
@login_required
@role_required('docente')
def salud_edit(rid):
    if request.method == 'POST':
        nombre   = (request.form.get('nombre') or '').strip()
        apellido = (request.form.get('apellido') or '').strip()
        puntaje  = int(request.form.get('puntaje') or 0)
        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""
                UPDATE registros_salud
                SET nombre=%s, apellido=%s, puntaje=%s
                WHERE id=%s
            """, (nombre, apellido, puntaje, rid))
            conn.commit()
        return redirect(url_for('salud.salud_list'))

    conn = get_connection()
    with conn.cursor() as c:
        c.execute("SELECT id, nombre, apellido, puntaje, fecha FROM registros_salud WHERE id=%s", (rid,))
        reg = c.fetchone()
        if reg and not isinstance(reg, dict):
            cols = [d[0] for d in (c.description or [])]
            reg = dict(zip(cols, reg))
    return render_template('crud_salud_form.html', registro=reg)

@salud_bp.route('/salud/<int:rid>/delete', methods=['POST'])
@login_required
@role_required('docente')
def salud_delete(rid):
    conn = get_connection()
    with conn.cursor() as c:
        c.execute("DELETE FROM registros_salud WHERE id=%s", (rid,))
        conn.commit()
    return redirect(url_for('salud.salud_list'))
