# saludos.py
from __future__ import annotations

# --- Flask / Utils ---
from flask import (
    Blueprint, render_template, Response, session, redirect, url_for,
    jsonify, request
)
from functools import wraps

# --- CV / ML ---
import cv2 as cv
import mediapipe as mp
import numpy as np

# --- Sistema / Otros ---
import os, time
from collections import deque, Counter
import unicodedata, re

# --- Base de datos ---
from basededatos import get_connection

# --- Modelo y utilidades propias ---
from model import KeyPointClassifier
from cv_utils import calc_landmark_list, pre_process_landmark, draw_landmarks


# ==========================
#    CONFIG / CONSTANTES
# ==========================
SALUDOS_TABLE       = "registros_saludos1"
SALUDOS_DIR         = os.path.join('model', 'keypoint_classifier', 'modelo_saludos')
SALUDOS_LABELS_PATH = os.path.join(SALUDOS_DIR, 'saludos_label.csv')
SALUDOS_TFLITE_PATH = os.path.join(SALUDOS_DIR, 'Asaludos.tflite')

EDGE_EPS      = 0.04
GATE_X_HALF   = 0.18
GATE_Y_TOP    = -0.06
GATE_Y_BOTTOM = -0.55

HOLD_SEC          = 1.0
WIN_VOTES         = 7
VOTOS_MIN         = 3
L3_PER_WORD_SEC   = 5.0
GAP_WINDOW        = 3.0  # ventana máxima entre pasos de una secuencia


# ==========================
#        HELPERS
# ==========================
def _ensure_tabla_saludos(conn):
    with conn.cursor() as c:
        c.execute(f"""
        CREATE TABLE IF NOT EXISTS {SALUDOS_TABLE} (
            id INT AUTO_INCREMENT PRIMARY KEY,
            nombre   VARCHAR(100) NOT NULL,
            apellido VARCHAR(100) NOT NULL,
            puntaje  INT NOT NULL,
            fecha    TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """)
    conn.commit()

def _read_labels(path: str):
    if not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8-sig') as f:
        return [ln.strip() for ln in f if ln.strip()]

def _norm_text(s: str) -> str:
    """minúscula, sin tildes, sin espacios (para keys y rutas de video)"""
    s = (s or '').strip().lower()
    s = unicodedata.normalize('NFD', s)
    s = ''.join(ch for ch in s if unicodedata.category(ch) != 'Mn')
    s = s.replace(' ', '')
    return s

def _pretty(word_key: str) -> str:
    """cómo se muestra en pantalla"""
    return {"porfavor": "por favor", "comoestas": "como estas"}.get(word_key, word_key)

def _video_for(display_word: str) -> str | None:
    """URL relativa del mp4 de referencia según la palabra mostrada."""
    key = _norm_text(display_word)
    return f"/static/video_saludos/{key}.mp4" if key else None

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


# ==========================
#       BLUEPRINT
# ==========================
saludos_bp = Blueprint('saludos', __name__)

# Reutilizar instancia de Hands creada en app.py (opcional)
_hands = None
def set_hands(hands_instance):
    global _hands
    _hands = hands_instance


# ==========================
#   ESTADO GLOBAL (UI)
# ==========================
saludos_level = 1              # 1=Basico, 2=Intermedio, 3=Avanzado
lv3_ready_flag_saludos = False # “¿Listo?” en L3
saludos_state = {
    "level": 1, "idx": 0, "total": 0, "current": "",
    "level_done": False,
    "show_refs": True,          # refs ON en L1/L2
    "waiting_ready": False,     # L3: esperando ¿Listo?
    "left": None,               # segundos restantes en L3
    "score": None,              # puntaje en L3
    "ref_video": None,          # URL mp4 de referencia (o None)
}


# ==========================
#         RUTAS
# ==========================
@saludos_bp.route('/saludos')
@login_required
@role_required('estudiante')
def pagina_saludos():
    return render_template('saludos.html')

@saludos_bp.route('/video_saludos')
@login_required
@role_required('estudiante')
def video_saludos():
    return Response(gen_frames_saludos(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@saludos_bp.route('/saludos/next_level', methods=['POST'])
@login_required
@role_required('estudiante')
def saludos_next_level():
    global saludos_level
    saludos_level = 1 if saludos_level >= 3 else (saludos_level + 1)
    return ('', 204)

@saludos_bp.route('/saludos/ready', methods=['POST'])
@login_required
@role_required('estudiante')
def saludos_ready():
    global lv3_ready_flag_saludos
    lv3_ready_flag_saludos = True
    return ('', 204)

@saludos_bp.route('/estado_saludos')
@login_required
def estado_saludos():
    """
    Expone el estado actual (incluye ref_video cuando corresponde).
    """
    st = dict(saludos_state or {})
    try:
        if st.get("show_refs") and st.get("current"):
            st["ref_video"] = _video_for(st["current"])
        else:
            st["ref_video"] = None
    except Exception:
        st["ref_video"] = None
    # Asegura campos básicos
    base = {
        "level": int(saludos_level), "idx": 0, "total": 0, "current": "",
        "level_done": False, "show_refs": True,
        "waiting_ready": False, "left": None, "score": None, "ref_video": None
    }
    base.update(st)
    return jsonify(base)


# ==========================
#     CRUD REGISTROS
# ==========================
@saludos_bp.route('/ver_registros_saludos')
@login_required
@role_required('docente','estudiante')
def ver_registros_saludos():
    try:
        conn = get_connection()
        _ensure_tabla_saludos(conn)
        with conn.cursor() as c:
            c.execute(f"""SELECT id, nombre, apellido, puntaje, fecha
                          FROM {SALUDOS_TABLE}
                          ORDER BY fecha DESC, id DESC""")
            registros = c.fetchall()
        return render_template('saludos_registros_crud.html',
                               registros=registros,
                               table_name=SALUDOS_TABLE)
    except Exception as e:
        print("❌ Error ver_registros_saludos:", e)
        return "Error al mostrar los registros de saludos.", 500

@saludos_bp.route('/registros_saludos/nuevo', methods=['POST'])
@login_required
@role_required('docente')
def registros_saludos_nuevo():
    try:
        nombre   = (request.form.get('nombre') or '').strip()
        apellido = (request.form.get('apellido') or '').strip()
        puntaje  = request.form.get('puntaje')
        if not (nombre and apellido and puntaje is not None):
            return "Faltan datos", 400
        try:
            puntaje = max(0, min(100, int(round(float(puntaje)))))
        except:
            return "Puntaje inválido", 400

        conn = get_connection()
        _ensure_tabla_saludos(conn)
        with conn.cursor() as c:
            c.execute(f"INSERT INTO {SALUDOS_TABLE} (nombre, apellido, puntaje) VALUES (%s,%s,%s)",
                      (nombre, apellido, puntaje))
        conn.commit()
        return redirect(url_for('saludos.ver_registros_saludos'))
    except Exception as e:
        print("❌ Error crear registro saludos:", e)
        return "Error al crear el registro.", 500

@saludos_bp.route('/registros_saludos/<int:rid>/editar', methods=['POST'])
@login_required
@role_required('docente')
def registros_saludos_editar(rid):
    try:
        nombre   = (request.form.get('nombre') or '').strip()
        apellido = (request.form.get('apellido') or '').strip()
        puntaje  = request.form.get('puntaje')
        if not (nombre and apellido and puntaje is not None):
            return "Faltan datos", 400
        try:
            puntaje = max(0, min(100, int(round(float(puntaje)))))
        except:
            return "Puntaje inválido", 400

        conn = get_connection()
        _ensure_tabla_saludos(conn)
        with conn.cursor() as c:
            c.execute(f"UPDATE {SALUDOS_TABLE} SET nombre=%s, apellido=%s, puntaje=%s WHERE id=%s",
                      (nombre, apellido, puntaje, rid))
        conn.commit()
        return redirect(url_for('saludos.ver_registros_saludos'))
    except Exception as e:
        print("❌ Error editar registro saludos:", e)
        return "Error al editar el registro.", 500

@saludos_bp.route('/registros_saludos/<int:rid>/eliminar', methods=['POST'])
@login_required
@role_required('docente')
def registros_saludos_eliminar(rid):
    try:
        conn = get_connection()
        _ensure_tabla_saludos(conn)
        with conn.cursor() as c:
            c.execute(f"DELETE FROM {SALUDOS_TABLE} WHERE id=%s", (rid,))
        conn.commit()
        return redirect(url_for('saludos.ver_registros_saludos'))
    except Exception as e:
        print("❌ Error eliminar registro saludos:", e)
        return "Error al eliminar el registro.", 500

@saludos_bp.route('/guardar_resultados_saludos', methods=['POST'])
@login_required
@role_required('estudiante')
def guardar_resultados_saludos():
    try:
        u = session.get('usuario') or {}
        nombre   = (u.get('nombre') or '').strip()
        apellido = (u.get('apellido') or '').strip()
        if not (nombre and apellido):
            return "Faltan datos de usuario en sesión (nombre/apellido).", 400

        punt = request.form.get('puntaje')
        if punt is None and request.is_json:
            punt = (request.json or {}).get('puntaje')
        if punt is None:
            punt = session.get('saludos_last_score')
        if punt is None:
            return "Falta puntaje.", 400
        puntaje = int(round(float(punt)))

        conn = get_connection()
        _ensure_tabla_saludos(conn)
        with conn.cursor() as c:
            c.execute(f"""INSERT INTO {SALUDOS_TABLE} (nombre, apellido, puntaje)
                          VALUES (%s, %s, %s)""", (nombre, apellido, puntaje))
        conn.commit()
        return redirect(url_for('saludos.ver_registros_saludos'))
    except Exception as e:
        print("❌ Error guardar_resultados_saludos:", e)
        return ("Error al guardar los resultados de saludos.", 500)


# ==========================
#     MODELO / MANOS
# ==========================
try:
    _saludos_cls = KeyPointClassifier(model_path=SALUDOS_TFLITE_PATH)
except Exception:
    _saludos_cls = KeyPointClassifier()  # fallback


def quadrant_from_tip(dx, dy, eps=EDGE_EPS):
    if abs(dx) < eps or abs(dy) < eps: return 0
    if dx >  eps and dy >  eps: return 1
    if dx < -eps and dy >  eps: return 2
    if dx < -eps and dy < -eps: return 3
    if dx >  eps and dy < -eps: return 4
    return 0

def gate_for(label_norm):
    """
    Reglas por etiqueta detectada (normalizada).
    Retorna dict con restricciones de cuadrante/bbox y manos requeridas.
    """
    cfg = {"quadrant": None, "allowed_quads": None, "bbox": None,
           "two_hands": False, "one_hand": False}

    # Q1 obligatorio por paso para hola/si/no (también ho/la, s/i, n/o)
    if label_norm in ("hola","ho","la","s","i","n","o","no"):
        cfg["quadrant"] = 1

    # Gracias: bbox central + 2 manos
    if label_norm in ("gracias","gra","cias"):
        cfg["bbox"] = (-GATE_X_HALF, GATE_X_HALF, GATE_Y_BOTTOM, GATE_Y_TOP)
        cfg["two_hands"] = True

    # Nombre: 2 manos
    if label_norm == "nombre":
        cfg["two_hands"] = True

    # Como-estas: como = 2 manos; estas sin restricción extra (relajado)
    if label_norm == "como":
        cfg["two_hands"] = True

    # Perdon: sólo {Q0,Q3,Q4}
    if label_norm == "perdon":
        cfg["allowed_quads"] = {0,3,4}

    return cfg


# ==========================
#       PIPE DE VIDEO
# ==========================
def gen_frames_saludos():
    """
    Flujo MJPEG del módulo SALUDOS con niveles y estado público.
    En L1/L2 expone `ref_video` (mp4) para la UI; en L3 se oculta.
    """
    global _hands, _saludos_cls, saludos_level, lv3_ready_flag_saludos, saludos_state

    # Carga labels
    labels = _read_labels(SALUDOS_LABELS_PATH)
    if not labels:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "sin labels en modelo_saludos/saludos_label.csv", (30, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2, cv.LINE_AA)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    # Mapeos
    id2name = {i: (n or '').strip() for i, n in enumerate(labels)}
    name2id = {_norm_text(n): i for i, n in enumerate(labels)}

    def available(word_key: str) -> bool:
        w = _norm_text(word_key)
        if w == "hola":
            return ("hola" in name2id) or ("ho" in name2id and "la" in name2id)
        if w == "gracias":
            return ("gracias" in name2id) or ("gra" in name2id and "cias" in name2id)
        if w == "si":
            return ("s" in name2id) and ("i" in name2id)
        if w == "no":
            return ("no" in name2id) or (("n" in name2id) and ("o" in name2id))
        if w == "porfavor":
            return ("porfavor" in name2id) or (("por" in name2id) and ("favor" in name2id))
        if w == "comoestas":
            return ("comoestas" in name2id) or ("como" in name2id and "estas" in name2id)
        if w in ("chau","bien","nombre","perdon"):
            return (w in name2id)
        return False

    objetivo_keys = ["hola","chau","porfavor","comoestas","gracias","bien","nombre","si","no","perdon"]
    objetivos = [w for w in objetivo_keys if available(w)]
    if not objetivos:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "No hay palabras disponibles en este modelo.", (18, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv.LINE_AA)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    # Hands
    if _hands is None:
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.7, min_tracking_confidence=0.5
        )
    else:
        hands = _hands

    # Cámara
    cap = cv.VideoCapture(0, cv.CAP_DSHOW) if hasattr(cv, "CAP_DSHOW") else cv.VideoCapture(0)
    try:
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv.CAP_PROP_FPS, 30)
    except Exception:
        pass

    if not cap.isOpened():
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "No se pudo abrir la camara (idx 0)", (30, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv.LINE_AA)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            time.sleep(0.05)
        return

    # ===== UI helpers =====
    def header(img, w, lvl):
        txt = {1:"LVL Basico",2:"LVL Intermedio",3:"LVL Avanzado (examen)"}[lvl]
        cv.putText(img, f"SALUDOS — {txt}", (10,30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        cv.line(img, (10,36), (w-10,36), (100,100,100), 1)

    def progress(img, i, total):
        cv.putText(img, f"Progreso: {i}/{total}", (10,60), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,200), 2)

    def target(img, key):
        cv.putText(img, f"Objetivo: {_pretty(key).upper()}",
                   (10,95), cv.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 2)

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

    # ===== Estado de corrida =====
    vote_buf = deque(maxlen=WIN_VOTES)

    # FSMs
    s_locked = i_locked = False; t_s = t_i = 0.0
    n_locked = o_locked = False; t_n = t_o = 0.0
    como_locked = estas_locked = False; t_como = t_estas = 0.0
    ho_locked = la_locked = False; t_ho = t_la = 0.0

    # ===== Config de nivel / secuencia =====
    seq_names = []
    show_refs = True
    timed_mode = False
    i_curr = 0
    holding = False
    hold_t0 = 0.0
    score = 100.0
    penalty = 0.0
    per_word_t0 = 0.0
    waiting_ready = False
    finished_saved = False

    def configure_level():
        nonlocal seq_names, show_refs, timed_mode, i_curr, holding, hold_t0
        nonlocal vote_buf
        nonlocal s_locked, i_locked, t_s, t_i
        nonlocal n_locked, o_locked, t_n, t_o
        nonlocal como_locked, estas_locked, t_como, t_estas
        nonlocal ho_locked, la_locked, t_ho, t_la
        nonlocal score, penalty, per_word_t0, waiting_ready, finished_saved
        global lv3_ready_flag_saludos

        import random
        try:
            _lvl = int(saludos_level)
        except Exception:
            _lvl = 1

        seq_names = list(objetivos)
        if _lvl in (2,3):
            random.shuffle(seq_names)

        show_refs   = (_lvl in (1,2))
        timed_mode  = (_lvl == 3)
        i_curr      = 0
        holding     = False
        hold_t0     = 0.0
        vote_buf.clear()

        # reset fsms
        s_locked = i_locked = False; t_s = t_i = 0.0
        n_locked = o_locked = False; t_n = t_o = 0.0
        como_locked = estas_locked = False; t_como = t_estas = 0.0
        ho_locked = la_locked = False; t_ho = t_la = 0.0

        score = 100.0
        penalty = (100.0 / max(1, len(seq_names)))
        per_word_t0 = 0.0

        if timed_mode:
            lv3_ready_flag_saludos = False
        waiting_ready = timed_mode and (not bool(lv3_ready_flag_saludos))
        finished_saved = False

        # Estado inicial público
        cur = _pretty(seq_names[0]) if seq_names else ""
        saludos_state.update({
            "level": _lvl, "idx": 0, "total": len(seq_names),
            "current": cur,
            "level_done": False, "show_refs": show_refs,
            "waiting_ready": waiting_ready,
            "left": (L3_PER_WORD_SEC if timed_mode else None),
            "score": (float(score) if timed_mode else None),
            "ref_video": (_video_for(cur) if show_refs and cur else None),
        })
        return _lvl

    _level = configure_level()

    def _clear_fsms():
        nonlocal s_locked, i_locked, t_s, t_i
        nonlocal n_locked, o_locked, t_n, t_o
        nonlocal como_locked, estas_locked, t_como, t_estas
        nonlocal ho_locked, la_locked, t_ho, t_la
        s_locked = i_locked = False; t_s = t_i = 0.0
        n_locked = o_locked = False; t_n = t_o = 0.0
        como_locked = estas_locked = False; t_como = t_estas = 0.0
        ho_locked = la_locked = False; t_ho = t_la = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            # Cambio de nivel “en caliente”
            try:
                new_level = int(saludos_level)
            except Exception:
                new_level = _level
            if new_level != _level:
                _level = configure_level()
                cv.putText(debug, f"Cambiado a nivel {_level}", (10, h-20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            header(debug, w, _level)
            progress(debug, i_curr, len(seq_names))
            if show_refs:
                draw_axes(debug); draw_gracias_zone(debug)

            # Fin del nivel
            if i_curr >= len(seq_names):
                msg = ("Nivel completado. Pulsa 'Siguiente nivel'."
                       if _level in (1,2) else f"Examen terminado. Puntaje: {round(score,1)}")
                (tw, th), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                cv.putText(debug, msg, ((w - tw)//2, h//2),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

                if _level == 3 and not finished_saved:
                    try: session['saludos_last_score'] = int(round(score))
                    except Exception: pass
                    finished_saved = True

                saludos_state.update({
                    "level": _level, "idx": len(seq_names), "total": len(seq_names),
                    "current": "", "level_done": True,
                    "show_refs": (_level in (1,2)),
                    "waiting_ready": False,
                    "left": 0.0 if _level==3 else None,
                    "score": float(score) if _level==3 else None,
                    "ref_video": None,
                })

                _, buffer = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                continue

            # L3: esperar “¿Listo?”
            if _level == 3 and per_word_t0 == 0.0:
                if not bool(lv3_ready_flag_saludos):
                    obj_key = seq_names[i_curr]
                    target(debug, obj_key)
                    cv.putText(debug, "DIFICIL: Pulsa '¿Listo?' en la página.",
                               (10, 135), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)

                    cur_disp = _pretty(obj_key)
                    saludos_state.update({
                        "level": _level, "idx": i_curr, "total": len(seq_names),
                        "current": cur_disp, "level_done": False,
                        "show_refs": False, "waiting_ready": True,
                        "left": L3_PER_WORD_SEC, "score": float(score),
                        "ref_video": None,
                    })

                    _, buffer = cv.imencode('.jpg', debug)
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                    continue
                else:
                    per_word_t0 = time.time()

            # Objetivo actual
            obj_key = seq_names[i_curr]
            target(debug, obj_key)

            # ----- MediaPipe + predicción -----
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB); rgb.flags.writeable = False
            results = hands.process(rgb); rgb.flags.writeable = True

            now = time.time()
            hand_count = 0
            if results and getattr(results, "multi_hand_landmarks", None):
                hand_count = len(results.multi_hand_landmarks)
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
                    name_norm = _norm_text(raw_name)
                    if not name_norm:
                        continue

                    # offsets normalizados desde el centro (para gates)
                    x8, y8 = lm[8] if len(lm) > 8 else (w//2, h//2)
                    cx, cy = w/2.0, h/2.0
                    dx = (x8 - cx) / float(w)
                    dy = - (y8 - cy) / float(h)
                    q  = quadrant_from_tip(dx, dy, EDGE_EPS)

                    cfg = gate_for(name_norm)
                    ok = True
                    if cfg["quadrant"] is not None:
                        ok = ok and (q == int(cfg["quadrant"]))
                    if cfg["allowed_quads"] is not None:
                        ok = ok and (q in cfg["allowed_quads"])
                    if cfg["bbox"] is not None:
                        xmin, xmax, ymin, ymax = cfg["bbox"]
                        ok = ok and (xmin <= dx <= xmax) and (ymin <= dy <= ymax)
                    if cfg["two_hands"]:
                        ok = ok and (hand_count >= 2)
                    if cfg["one_hand"]:
                        ok = ok and (hand_count == 1)

                    cv.circle(debug, (x8, y8), 6, (0,255,0) if ok else (140,140,140), -1)
                    if ok:
                        vote_buf.append(name_norm)

            counts = Counter(vote_buf)

            # ----- Reglas por palabra -----
            # HOLA: (ho -> la) o etiqueta directa
            cnt_ho = counts.get("ho", 0)
            cnt_la = counts.get("la", 0)
            if not ho_locked and cnt_ho >= VOTOS_MIN:
                ho_locked = True; t_ho = now; vote_buf.clear()
            elif ho_locked and not la_locked:
                if (now - t_ho) > GAP_WINDOW:
                    ho_locked = False
                elif cnt_la >= VOTOS_MIN:
                    la_locked = True; t_la = now
            hola_seq_ok    = (ho_locked and la_locked)
            hola_direct_ok = counts.get("hola", 0) >= VOTOS_MIN
            hola_ok        = hola_seq_ok or hola_direct_ok

            # GRACIAS: (gra + cias) o etiqueta directa (gates ya aplican)
            gracias_ok = (counts.get("gracias", 0) >= VOTOS_MIN) or \
                         (counts.get("gra", 0) >= VOTOS_MIN and counts.get("cias", 0) >= VOTOS_MIN)

            # Simples
            chau_ok   = counts.get("chau", 0)   >= VOTOS_MIN
            bien_ok   = counts.get("bien", 0)   >= VOTOS_MIN
            nombre_ok = counts.get("nombre", 0) >= VOTOS_MIN
            perdon_ok = counts.get("perdon", 0) >= VOTOS_MIN

            porfavor_ok = counts.get("porfavor", 0) >= VOTOS_MIN or \
                          (counts.get("por", 0) >= VOTOS_MIN and counts.get("favor", 0) >= VOTOS_MIN)

            # SI: s -> i
            cnt_s = counts.get("s", 0); cnt_i = counts.get("i", 0)
            if not s_locked and cnt_s >= VOTOS_MIN:
                s_locked = True; t_s = now; vote_buf.clear()
            elif s_locked and not i_locked:
                if (now - t_s) > GAP_WINDOW:
                    s_locked = False
                elif cnt_i >= VOTOS_MIN:
                    i_locked = True; t_i = now
            si_ok = (s_locked and i_locked)

            # NO: n -> o
            cnt_n = counts.get("n", 0); cnt_o = counts.get("o", 0)
            if not n_locked and cnt_n >= VOTOS_MIN:
                n_locked = True; t_n = now; vote_buf.clear()
            elif n_locked and not o_locked:
                if (now - t_n) > GAP_WINDOW:
                    n_locked = False
                elif cnt_o >= VOTOS_MIN:
                    o_locked = True; t_o = now
            no_seq_ok    = (n_locked and o_locked)
            no_direct_ok = counts.get("no", 0) >= VOTOS_MIN
            no_ok        = no_seq_ok or no_direct_ok

            # COMO ESTAS: como -> estas (relajado en 'estas')
            cnt_como  = counts.get("como", 0)
            cnt_estas = counts.get("estas", 0)
            if not como_locked and cnt_como >= VOTOS_MIN:
                como_locked = True; t_como = now; vote_buf.clear()
            elif como_locked and not estas_locked:
                if (now - t_como) > GAP_WINDOW:
                    como_locked = False
                elif cnt_estas >= VOTOS_MIN:
                    estas_locked = True; t_estas = now
            comoestas_seq_ok    = (como_locked and estas_locked)
            comoestas_direct_ok = counts.get("comoestas", 0) >= VOTOS_MIN
            comoestas_ok        = comoestas_seq_ok or comoestas_direct_ok

            correcto = (
                (obj_key == "hola"      and hola_ok) or
                (obj_key == "gracias"   and gracias_ok) or
                (obj_key == "si"        and si_ok) or
                (obj_key == "no"        and no_ok) or
                (obj_key == "chau"      and chau_ok) or
                (obj_key == "bien"      and bien_ok) or
                (obj_key == "nombre"    and nombre_ok) or
                (obj_key == "perdon"    and perdon_ok) or
                (obj_key == "porfavor"  and porfavor_ok) or
                (obj_key == "comoestas" and comoestas_ok)
            )

            # Resets por timeout si se pierde la secuencia
            if obj_key == "si" and s_locked and (now - t_s) > GAP_WINDOW and not i_locked:
                s_locked = False
            if obj_key == "no" and n_locked and (now - t_n) > GAP_WINDOW and not o_locked:
                n_locked = False
            if obj_key == "comoestas" and como_locked and (now - t_como) > GAP_WINDOW and not estas_locked:
                como_locked = False
            if obj_key == "hola" and ho_locked and (now - t_ho) > GAP_WINDOW and not la_locked:
                ho_locked = False

            # HOLD + avance / cronómetro
            if correcto:
                if not holding:
                    holding = True; hold_t0 = now
                held = now - hold_t0
            else:
                holding = False; held = 0.0

            if holding:
                frac = min(1.0, held / HOLD_SEC)
                cv.putText(debug, f"Sosteniendo correcto: {held:0.1f}s",
                           (10,165), cv.FONT_HERSHEY_SIMPLEX, 0.85, (40,220,40), 2)
                cv.rectangle(debug, (10,175), (10+int(300*frac),195), (40,220,40), -1)
                cv.rectangle(debug, (10,175), (310,195), (100,100,100), 1)

            left_val = None
            if _level == 3:
                if per_word_t0 == 0.0:
                    per_word_t0 = time.time()
                elapsed = now - per_word_t0
                left    = max(0.0, L3_PER_WORD_SEC - elapsed)
                left_val = left
                cv.putText(debug, f"Tiempo: {left:0.1f}s", (10,135),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)

                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0
                    _clear_fsms(); per_word_t0 = time.time()
                elif left <= 0.0:
                    score = max(0.0, score - (100.0/max(1,len(seq_names))))
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0
                    _clear_fsms(); per_word_t0 = time.time()
            else:
                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0
                    _clear_fsms()

            # ---- Actualizar estado público (incluye ref_video) ----
            cur_disp = _pretty(seq_names[i_curr]) if i_curr < len(seq_names) else ""
            show_refs_now = (_level in (1,2))
            saludos_state.update({
                "level": _level,
                "idx": i_curr,
                "total": len(seq_names),
                "current": cur_disp,
                "level_done": (i_curr >= len(seq_names)),
                "show_refs": show_refs_now,
                "waiting_ready": False if _level != 3 else (per_word_t0 == 0.0),
                "left": (float(left_val) if _level==3 else None),
                "score": (float(score) if _level==3 else None),
                "ref_video": (_video_for(cur_disp) if show_refs_now and cur_disp else None),
            })

            # Emitir frame
            _, buffer = cv.imencode('.jpg', debug)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    finally:
        try: cap.release()
        except: pass
