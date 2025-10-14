import csv
import copy
import argparse
import itertools
from collections import Counter
from collections import deque
from flask import Flask, render_template, Response
import cv2 as cv
import numpy as np
import mediapipe as mp
from utils import CvFpsCalc
from model import KeyPointClassifier
from flask import jsonify, request
from basededatos import get_connection
# --- NUEVO: utilidades para etiquetas estáticas (AÑADIR/LEER)fsafdffsdf ---
import threading
import time
import os
import requests
# app.py
import secrets
from flask import Flask, session, request, Blueprint
from stream_bridge import push_jpeg  # <- ya creado por ti
from flask import Flask, render_template, request, redirect, url_for, session, flash

app = Flask(__name__)
app.config['SECRET_KEY'] = app.config.get('SECRET_KEY') or 'cambia-esto'
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024  # (opcional) límite 2MB por POST
app.config['SESSION_COOKIE_SECURE'] = True          # estás en HTTPS
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'       # por defecto
# --- Estado global de captura "tap" ---
number = -1      # etiqueta programada (-1 = ninguna)
mode = 0         # 0=idle, 1=guardar estático, 2=trayectoria (si la usas)


# Grupo activo para "tap-capture" (logging_csv) y para previsualizar predicción
# 'default' -> ABC1_model ; 'abc2' -> ABC2_model
capture_group = 'default'


# === AUTO-CAPTURA ESTÁTICAS ===
burst_state = {
    'active': False,
    'label': -1,
    'target': 'main',      # 'main' o 'saludos'
    'delay': 5.0,          # segundos antes de empezar
    'count': 50,           # número de muestras a guardar
    'interval': 0.10,      # segundos entre muestras (~10 Hz)
    't0': None,            # timestamp de inicio (para countdown)
    'last': 0.0,           # último guardado
    'saved': 0             # cuántas llevamos
}

# === REGLAS DE REGIÓN CARTESIANA (normalizada al centro) ===
# Sistema: origen = centro del frame; x>0 derecha; y>0 ARRIBA (flip vertical)
REGION_RULES = {
    'global': None,  # sin gating global
    # Reglas por módulo/grupo:
    'saludos': {
        # Cambia 'half'/'quadrant'/'bbox_norm' según necesites
        'ho': {'type': 'half', 'value': 'right'},   # solo mitad derecha (x >= 0)
        'la': {'type': 'half', 'value': 'right'},   # idem (puedes poner otra)
    }
}

def hand_center_px_from_landmarks(landmark_list):
    xs = [p[0] for p in landmark_list]; ys = [p[1] for p in landmark_list]
    return (int(sum(xs)/len(xs)), int(sum(ys)/len(ys)))

def to_center_norm(x_px, y_px, img_w, img_h):
    # x: -1 .. 1 (izq..der), y: -1 .. 1 (abajo..arriba)  → y positivo hacia ARRIBA
    cx = (x_px - img_w/2) / (img_w/2)
    cy = (img_h/2 - y_px) / (img_h/2)
    return cx, cy

def region_pass(cx, cy, spec):
    """spec: {'type':'half'|'quadrant'|'bbox_norm', ...} en coords normalizadas al centro."""
    if not spec: 
        return True
    t = (spec.get('type') or '').lower()
    if t == 'half':
        v = (spec.get('value') or '').lower()
        return {
            'right':  cx >= 0,
            'left':   cx <= 0,
            'top':    cy >= 0,
            'bottom': cy <= 0,
        }.get(v, True)
    if t == 'quadrant':
        q = int(spec.get('value', 0))
        return (
            (q == 1 and cx >= 0 and cy >= 0) or
            (q == 2 and cx <= 0 and cy >= 0) or
            (q == 3 and cx <= 0 and cy <= 0) or
            (q == 4 and cx >= 0 and cy <= 0)
        )
    if t == 'bbox_norm':
        xmin = spec.get('xmin', -1.0); xmax = spec.get('xmax', 1.0)
        ymin = spec.get('ymin', -1.0); ymax = spec.get('ymax', 1.0)
        return (xmin <= cx <= xmax) and (ymin <= cy <= ymax)
    return True

def draw_axes_and_probe(img, cx_norm, cy_norm, pass_ok, px, py):
    """Ejes, punto de centro de mano y color según pase/no."""
    h, w = img.shape[:2]
    # ejes
    cv.line(img, (w//2, 0), (w//2, h), (80,80,80), 1)
    cv.line(img, (0, h//2), (w, h//2), (80,80,80), 1)
    # punto del centro
    col = (40, 220, 40) if pass_ok else (0, 0, 255)
    cv.circle(img, (px, py), 6, col, -1)
    cv.putText(img, f"x={cx_norm:+.2f}  y={cy_norm:+.2f}", (10, h-12),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv.LINE_AA)

def _post_json(url, payload, timeout=1.5):
    try:
        requests.post(url, json=payload, timeout=timeout)
    except Exception as e:
        print(f"[ESP32] POST error to {url}: {e}")

def esp32_event(text="FELICIDADES!"):
    # Dispara el “ACIERTO” en el ESP32 (no bloqueante)
    threading.Thread(
        target=_post_json,
        args=(f"{ESP32_BASE}/event", {"type":"acierto", "text": text}, 1.5),
        daemon=True
    ).start()

def esp32_off():
    # Apaga todo en el ESP32 (no bloqueante)
    threading.Thread(
        target=_post_json,
        args=(f"{ESP32_BASE}/off", {}, 1.5),
        daemon=True
    ).start()

# === Config ESP32 ===
# Puedes usar mDNS (http://esp32-lsb.local) o la IP estática que te asigne el router.
ESP32_BASE = 'http://192.168.0.81'


# Un solo stream de cámara a la vez
stream_lock = threading.Lock()


LABELS_PATH = 'model/keypoint_classifier/ABC1_model/keypoint_classifier_label.csv'
KEYPOINT_CSV_PATH = 'model/keypoint_classifier/ABC1_model/keypoint.csv'
POINT_HISTORY_CSV_PATH = 'model/point_history_classifier/point_history.csv'
# === ABC2: rutas de labels / dataset de keypoints / modelo ===
ABC2_LABELS_PATH = 'model/keypoint_classifier/ABC2_model/ABC2_label.csv'
ABC2_CSV_PATH    = 'model/keypoint_classifier/ABC2_model/ABC2.csv'
ABC2_TFLITE_PATH = 'model/keypoint_classifier/ABC2_model/ABC2.tflite'
# === ABC3: rutas de labels / dataset de keypoints / modelo ===
ABC3_LABELS_PATH = 'model/keypoint_classifier/ABC3_model/ABC3_label.csv'
ABC3_CSV_PATH    = 'model/keypoint_classifier/ABC3_model/ABC3.csv'
ABC3_TFLITE_PATH = 'model/keypoint_classifier/ABC3_model/ABC3.tflite'

labels_lock = threading.Lock()  # ← AQUÍ creas el lock de módulo
labels = []


def append_keypoint_row_to_csv(label_idx, feat_list, target='main'):
    """
    Guarda una fila [label, 42 floats] en el CSV del grupo indicado.
    target puede ser: 'main' (== default), 'saludos', 'salud', etc.
    """
    t = (target or 'main').strip().lower()
    if t == 'main':  # compat
        t = 'default'
    path = GROUP_CSVS.get(t, KEYPOINT_CSV_PATH)
    ensure_file(path)
    with open(path, 'a', newline='') as f:
        csv.writer(f).writerow([label_idx, *feat_list])

# === LABELS POR GRUPO (1 etiqueta por línea) ===
SALUDOS_LABELS_PATH = 'model/keypoint_classifier/modelo_saludos/saludos_label.csv'
SALUD_LABELS_PATH   = 'model/keypoint_classifier/SALUD_model/salud_label.csv' 
# Mapa de grupos -> archivo de labels
GROUP_LABELS = {
    'default': LABELS_PATH,           # ya existente
    'saludos': SALUDOS_LABELS_PATH, 
    'salud':   SALUD_LABELS_PATH,   
    'abc2': ABC2_LABELS_PATH,
    'abc3':    ABC3_LABELS_PATH,   # ← NUEVO
}

# (si no lo tienes aún) DATASETS DE KEYPOINTS por grupo
KEYPOINT_CSV_SALUDOS = 'model/keypoint_classifier/modelo_saludos/saludos.csv'
KEYPOINT_CSV_SALUD   = 'model/keypoint_classifier/SALUD_model/salud.csv'    
GROUP_CSVS = {
    'default': KEYPOINT_CSV_PATH,
    'saludos': KEYPOINT_CSV_SALUDOS,
    'salud':   KEYPOINT_CSV_SALUD,  
    'abc2': ABC2_CSV_PATH,
    'abc3':    ABC3_CSV_PATH,      # ← NUEVO

}


def load_labels_abc3():
    ensure_file(ABC3_LABELS_PATH)
    out = []
    with open(ABC3_LABELS_PATH, encoding='utf-8-sig', newline='') as f:
        r = csv.reader(f)
        for row in r:
            if not row: 
                continue
            name = (row[0] if isinstance(row, list) else str(row)).strip()
            if name:
                out.append(name)
    return out

def get_active_group_for_preview():
    """
    Grupo 'visual' que usaremos para la predicción/etiqueta sobre el frame.
    Si hay ráfaga (auto-captura), prioriza su target; si no, usa capture_group.
    """
    g = capture_group
    if burst_state.get('active'):
        g = (burst_state.get('target') or 'default')
    return (g or 'default').strip().lower()

def safe_predict_for(processed, group):
    g = (group or 'default').strip().lower()
    if g == 'abc2':
        clf = classifier_abc2
    elif g == 'abc3':
        clf = classifier_abc3
    elif g == 'salud' and 'classifier_salud' in globals() and classifier_salud:
        clf = classifier_salud
    else:
        clf = classifier

    labs = load_labels_for(g)
    try:
        cid = int(clf(processed))
    except Exception:
        return -1, None

    if 0 <= cid < len(labs):
        return cid, labs[cid]
    return cid, None






# Aviso una sola vez si hay desajuste modelo/labels
warned_label_mismatch = False



def load_labels_for(group: str):
    """Lee labels del grupo (1 por línea). Para 'default' usa el CSV por defecto."""
    group = (group or 'default').strip().lower()
    path = GROUP_LABELS.get(group, LABELS_PATH)
    ensure_file(path)
    with open(path, encoding='utf-8-sig') as f:
        return [line.strip() for line in f if line.strip()]

def append_label_for(group: str, name: str):
    """Agrega una etiqueta al archivo de labels del grupo (si no existe, la crea)."""
    group = (group or 'default').strip().lower()
    path = GROUP_LABELS.get(group, LABELS_PATH)
    ensure_file(path)
    # Evitar duplicados (case-insensitive)
    current = load_labels_for(group)
    if any((name or '').strip().lower() == (x or '').strip().lower() for x in current):
        return current.index(name), current  # ya existe
    with open(path, 'a', encoding='utf-8-sig', newline='') as f:
        csv.writer(f).writerow([name])
    new_list = load_labels_for(group)
    return len(new_list)-1, new_list


def safe_predict_label(processed):
    """
    Devuelve (class_id, etiqueta | None).
    Nunca lanza IndexError aunque el id esté fuera de rango.
    """
    global warned_label_mismatch
    try:
        cid = int(classifier(processed))
    except Exception:
        return -1, None

    if 0 <= cid < len(labels):
        return cid, labels[cid]

    # id inválido → registra un aviso solo la primera vez
    if not warned_label_mismatch:
        print(f"⚠️ Predicción fuera de rango: id={cid}, len(labels)={len(labels)}. "
              f"Revisa que keypoint_classifier_label.csv tenga una fila por clase del modelo.")
        warned_label_mismatch = True
    return cid, None


def load_labels():
    global labels
    with open(LABELS_PATH, encoding='utf-8-sig') as f:
        labels = [line.strip() for line in f if line.strip()]


# Carga inicial
load_labels()


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help='cap width', type=int, default=960)
    parser.add_argument("--height", help='cap height', type=int, default=540)

    parser.add_argument('--use_static_image_mode', action='store_true')
    parser.add_argument("--min_detection_confidence",
                        help='min_detection_confidence',
                        type=float,
                        default=0.7)
    parser.add_argument("--min_tracking_confidence",
                        help='min_tracking_confidence',
                        type=int,
                        default=0.5)

    args = parser.parse_args()

    return args


def main():
    # Argument parsing #################################################################
    args = get_args()

    cap_device = args.device
    cap_width = args.width
    cap_height = args.height

    use_static_image_mode = args.use_static_image_mode
    min_detection_confidence = args.min_detection_confidence
    min_tracking_confidence = args.min_tracking_confidence

    use_brect = True

    # Camera preparation ###############################################################
    cap = cv.VideoCapture(cap_device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)

    # Model load #############################################################
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=use_static_image_mode,
        max_num_hands=2,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    keypoint_classifier = KeyPointClassifier()

    point_history_classifier = PointHistoryClassifier()

    # Read labels ###########################################################
    with open('model/keypoint_classifier/keypoint_classifier_label.csv',
              encoding='utf-8-sig') as f:
        keypoint_classifier_labels = csv.reader(f)
        keypoint_classifier_labels = [
            row[0] for row in keypoint_classifier_labels
        ]
    with open(
            'model/point_history_classifier/point_history_classifier_label.csv',
            encoding='utf-8-sig') as f:
        point_history_classifier_labels = csv.reader(f)
        point_history_classifier_labels = [
            row[0] for row in point_history_classifier_labels
        ]

    # FPS Measurement ########################################################
    cvFpsCalc = CvFpsCalc(buffer_len=10)

    # Coordinate history #################################################################
    history_length = 16
    point_history = deque(maxlen=history_length)

    # Finger gesture history ################################################
    finger_gesture_history = deque(maxlen=history_length)

    #  ########################################################################
    mode = 0

    while True:
        fps = cvFpsCalc.get()

        # Process Key (ESC: end) #################################################
        key = cv.waitKey(10)
        if key == 27:  # ESC
            break
        number, mode = select_mode(key, mode)

        # Camera capture #####################################################
        ret, image = cap.read()
        if not ret:
            break
        image = cv.flip(image, 1)  # Mirror display
        debug_image = copy.deepcopy(image)

        # Detection implementation #############################################################
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)

        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True

        #  ####################################################################
        if results.multi_hand_landmarks is not None:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                  results.multi_handedness):
                # Bounding box calculation
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                # Landmark calculation
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)

                # Conversion to relative coordinates / normalized coordinates
                pre_processed_landmark_list = pre_process_landmark(
                    landmark_list)
                pre_processed_point_history_list = pre_process_point_history(
                    debug_image, point_history)
                # Write to the dataset file
                logging_csv(number, mode, pre_processed_landmark_list,
                            pre_processed_point_history_list)

                # Hand sign classification
                hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
                if hand_sign_id == 2:  # Point gesture
                    point_history.append(landmark_list[8])
                else:
                    point_history.append([0, 0])

                # Finger gesture classification
                finger_gesture_id = 0
                point_history_len = len(pre_processed_point_history_list)
                if point_history_len == (history_length * 2):
                    finger_gesture_id = point_history_classifier(
                        pre_processed_point_history_list)

                # Calculates the gesture IDs in the latest detection
                finger_gesture_history.append(finger_gesture_id)
                most_common_fg_id = Counter(
                    finger_gesture_history).most_common()

                # Drawing part
                debug_image = draw_bounding_rect(use_brect, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image,
                    brect,
                    handedness,
                    keypoint_classifier_labels[hand_sign_id],
                    point_history_classifier_labels[most_common_fg_id[0][0]],
                )
        else:
            point_history.append([0, 0])

        debug_image = draw_point_history(debug_image, point_history)
        debug_image = draw_info(debug_image, fps, mode, number)

        # Screen reflection #############################################################
        cv.imshow('Hand Gesture Recognition', debug_image)

    cap.release()
    cv.destroyAllWindows()


def select_mode(key, mode):
    number = -1
    if 97 <= key <= 122:  # Teclas 'a' a 'z'
        number = key - 97  # a=0, ..., z=25
    elif 48 <= key <= 57:  # Teclas '0' a '9'
        number = key - 48 + 26  # 0=26, ..., 9=35
    elif key == 46:  # '.' (tecla punto) → clase 36
        number = 36
    elif key == 44:  # ',' → clase 37
        number = 37
    elif key == 59:  # ';' → clase 38
        number = 38
    elif key == 39:  # '\'' → clase 39
        number = 39
    elif key == 91:  # '[' → clase 40
        number = 40
    # Puedes seguir añadiendo teclas para más clases si lo necesitas

    # Cambiar modo
    if key == 110:  # n → normal (sin guardar)
        mode = 0
    elif key == 107:  # k → guardar keypoints
        mode = 1
    elif key == 104:  # h → guardar historia de movimiento
        mode = 2

    return number, mode



def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        # Outer rectangle
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]),
                     (0, 0, 0), 1)

    return image


def draw_info_text(image, brect, handedness, hand_sign_text,
                   finger_gesture_text):
    cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22),
                 (0, 0, 0), -1)

    info_text = handedness.classification[0].label[0:]
    if hand_sign_text != "":
        info_text = info_text + ':' + hand_sign_text
    cv.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)

    if finger_gesture_text != "":
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                   cv.LINE_AA)

    return image


def draw_point_history(image, point_history):
    for index, point in enumerate(point_history):
        if point[0] != 0 and point[1] != 0:
            cv.circle(image, (point[0], point[1]), 1 + int(index / 2),
                      (152, 251, 152), 2)

    return image


def draw_info(image, fps, mode, number):
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (255, 255, 255), 2, cv.LINE_AA)

    mode_string = ['Logging Key Point', 'Logging Point History']
    if 1 <= mode <= 2:
        cv.putText(image, "MODE:" + mode_string[mode - 1], (10, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                   cv.LINE_AA)
        if 0 <= number <= 9:
            cv.putText(image, "NUM:" + str(number), (10, 110),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                       cv.LINE_AA)
    return image


from functools import wraps

def login_required(f):
    @wraps(f)
    def wrap(*args, **kwargs):
        if 'usuario' in session:
            return f(*args, **kwargs)
        else:
            return redirect(url_for('login'))
    return wrap

def role_required(*roles):
    def deco(f):
        @wraps(f)
        def wrap(*args, **kwargs):
            u = session.get('usuario')
            if not u:
                return redirect(url_for('login'))
            # intenta leer 'rol' robustamente
            rol = None
            try:
                if isinstance(u, dict):
                    rol = (u.get('rol') or '').strip().lower()
                else:
                    rol = (u['rol'] or '').strip().lower()
            except Exception:
                rol = None
            if rol not in [r.lower() for r in roles]:
                return "No autorizado para esta sección.", 403
            return f(*args, **kwargs)
        return wrap
    return deco

app = Flask(__name__)



# === CONFIG MÓDULO ABECEDARIO ===
ABECEDARIO_SIN_BIO = True   # True = NO guardar bpm/distancia; False = como antes

from flask import Flask, render_template, request, redirect, url_for, session
import csv
import copy
import argparse
import itertools
from collections import Counter
from collections import deque
from flask import Flask, render_template, Response
import cv2 as cv
import numpy as np
import time
from utils import CvFpsCalc
from model import KeyPointClassifier
from model import PointHistoryClassifier
import threading



letra_idx = 0  # GLOBAL para el módulo abecedario
reiniciar_flag = False
bpm_value = "---"
distancia_value = "---"
app.secret_key = 'clave_secreta'  # Asegúrate de tener esto

from saludos import saludos_bp, set_hands as saludos_set_hands
app.register_blueprint(saludos_bp)


from abecedario import abecedario_bp
app.register_blueprint(abecedario_bp)


from cv_utils import (
    ensure_file, calc_bounding_rect, calc_landmark_list,
    pre_process_landmark, draw_landmarks, largest_hand
)

from abc2 import abc2_bp
app.register_blueprint(abc2_bp)


from abc3 import abc3_bp
app.register_blueprint(abc3_bp)

# app.py
from salud import salud_bp, set_hands as salud_set_hands
app.register_blueprint(salud_bp)

@app.context_processor
def inject_role_flags():
    u = session.get('usuario') or {}
    rol = (u.get('rol') or '').strip().lower()
    return {
        'rol_actual': rol,
        'es_docente': (rol == 'docente'),
        'es_estudiante': (rol == 'estudiante'),
        'es_servicio': (rol == 'servicio'),
        'usuario_sesion': u
    }

def _is_fetch():
    accept = (request.headers.get('Accept') or '')
    return (
        request.headers.get('X-Requested-With') == 'fetch'
        or 'application/json' in accept
        or request.is_json
    )

def _fetch_registro_abecedario(rid: int):
    conn = get_connection()
    with conn.cursor() as c:
        if ABECEDARIO_SIN_BIO:
            c.execute("""SELECT id, nombre, apellido, puntaje, fecha
                         FROM registros_abecedario1 WHERE id=%s""", (rid,))
            cols = ['id','nombre','apellido','puntaje','fecha']
        else:
            c.execute("""SELECT id, nombre, apellido, bpm, distancia, puntaje, fecha
                         FROM registros_abecedario1 WHERE id=%s""", (rid,))
            cols = ['id','nombre','apellido','bpm','distancia','puntaje','fecha']
        row = c.fetchone()
    if row is None:
        return None
    return row if isinstance(row, dict) else dict(zip(cols, row))


@app.route('/capture_burst', methods=['POST'])
@login_required
@role_required('servicio')
def capture_burst():
    """
    Inicia una auto-captura: espera delay_seconds y luego guarda 'count' muestras a interval_ms.
    JSON: { "label":int, "delay_seconds":5, "count":50, "interval_ms":100, "target":"main|saludos" }
    """
    data = request.get_json(silent=True) or {}
    try:
        label = int(data.get('label'))
    except Exception:
        return ("Etiqueta inválida.", 400)

    delay = float(data.get('delay_seconds', 5))
    count = int(data.get('count', 50))
    interval_ms = float(data.get('interval_ms', 100))
    target = (data.get('target') or 'main').lower()
    if target == 'main':
        target = 'default'
    # valida contra los grupos que realmente existen
    if target not in GROUP_CSVS:
        target = 'default'


    # Validación básica contra labels "main"
    load_labels()
    if target == 'main' and not (0 <= label < len(labels)):
        return ("Etiqueta fuera de rango.", 400)

    global burst_state
    burst_state.update({
        'active': True,
        'label': label,
        'target': target,
        'delay': max(0.0, delay),
        'count': max(1, count),
        'interval': max(0.033, interval_ms / 1000.0),
        't0': None,
        'last': 0.0,
        'saved': 0
    })
    return ('', 204)



@app.route('/capture_once_group/<group>/<int:label>', methods=['POST'])
@login_required
@role_required('servicio')
def capture_once_group(group, label):
    global number, mode, capture_group
    if group not in GROUP_CSVS:
        return (f"Grupo desconocido: {group}", 400)
    # Validación contra labels del grupo:
    labs = load_labels_for(group)
    if not (0 <= label < len(labs)):
        return ("Etiqueta fuera de rango para este grupo.", 400)
    capture_group = group
    number = label
    mode = 1
    return ('', 204)


@app.route('/labels')
@login_required
@role_required('servicio')
def get_labels():
    group = (request.args.get('group') or 'default').strip().lower()
    if group == 'default':
        load_labels()  # refresca global
        out = labels
    else:
        out = load_labels_for(group)
    return {'group': group, 'labels': out, 'count': len(out)}

@app.route('/add_label_group/<group>', methods=['POST'])
@login_required
@role_required('servicio')
def add_label_group(group):
    try:
        data = request.get_json(silent=True) or {}
        name = (data.get('name') or '').strip()
        if not name:
            return ("Nombre de seña vacío.", 400)
        if ',' in name:
            return ("El nombre no puede contener coma (,).", 400)

        idx, lst = append_label_for(group, name)
        return jsonify({'ok': True, 'group': group, 'index': idx, 'labels': lst})
    except Exception as e:
        return (f"Error al agregar etiqueta al grupo '{group}': {e}", 500)

@app.before_request
def _ensure_bridge_uid():
    if 'brid_uid' not in session:
        session['brid_uid'] = secrets.token_hex(8)

# app.py  (/u/frame)
@app.post('/u/frame')
def ingest_frame():
    # SIEMPRE por sesión (evita choque si el mismo usuario abre 2 dispositivos)
    u = session.get('usuario') or {}
    sid = str(session.get('brid_uid'))
    uid = f"{u.get('id')}-{sid}" if u.get('id') is not None else sid

    data = request.get_data()  # llega como image/jpeg (blob del canvas)
    if not data:
        return ('bad frame', 400)
    push_jpeg(uid, data)
    return ('', 204)


@app.route('/video_feed')
@login_required
@role_required('servicio')
def video_feed():
    global capture_group
    g = (request.args.get('group') or capture_group or 'default').strip().lower()
    if g not in GROUP_CSVS:
        g = 'default'
    capture_group = g
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


def guardar_resultados_abc2_async(nombre, apellido, score, usuario_id=None):
    """
    Inserta en registros_abc2 sin bloquear el stream.
    Acepta usuario_id (puede ser None si tu columna lo permite).
    """
    def _worker(nombre, apellido, score, usuario_id):
        try:
            conn = get_connection()
            with conn.cursor() as c:
                # Ajusta según tu esquema: si usuario_id puede ser NULL, esto va bien.
                if usuario_id is None:
                    c.execute("""
                        INSERT INTO registros_abc2 (nombre, apellido, puntaje)
                        VALUES (%s, %s, %s)
                    """, (nombre, apellido, int(round(float(score)))))
                else:
                    c.execute("""
                        INSERT INTO registros_abc2 (usuario_id, nombre, apellido, puntaje)
                        VALUES (%s, %s, %s, %s)
                    """, (int(usuario_id), nombre, apellido, int(round(float(score)))))
            conn.commit()
        except Exception as e:
            # NO rompas el stream por guardar. Loguea y sigue.
            print(f"[ABC2] Error guardando resultados: {e}")
        finally:
            try:
                conn.close()
            except:
                pass

    # Lanza el guardado en un hilo daemon (no bloquea el MJPEG)
    t = threading.Thread(target=_worker, args=(nombre, apellido, score, usuario_id), daemon=True)
    t.start()


def guardar_resultados_abc2(usuario_id, nombre, apellido, score_value):
    """
    Inserta un registro en registros_abc2:
      (usuario_id, nombre, apellido, puntaje, fecha=NOW()).
    Hace commit SIEMPRE.
    """
    if not nombre or not apellido:
        raise RuntimeError("Faltan nombre/apellido.")

    puntaje_int = int(round(float(score_value)))

    conn = get_connection()
    with conn.cursor() as c:
        # Si tu columna usuario_id permite NULL → puedes pasar None.
        # Si es NOT NULL, asegúrate de que 'usuario_id' exista en sesión.
        c.execute("""
            INSERT INTO registros_abc2 (usuario_id, nombre, apellido, puntaje, fecha)
            VALUES (%s, %s, %s, %s, NOW())
        """, (usuario_id, nombre, apellido, puntaje_int))
        conn.commit()


        
# ------------------ FUNCIÓN DE GUARDADO ------------------
def guardar_registro_completo(usuario_id, bpm, distancia, puntaje, tiempo_espera, modulo):
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("""
                INSERT INTO registros_completos (usuario_id, bpm, distancia, puntaje, tiempo_espera, modulo)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (usuario_id, bpm, distancia, puntaje, tiempo_espera, modulo))
            conn.commit()
            print("✅ Registro completo guardado correctamente.")
    except Exception as e:
        print(f"❌ Error al guardar registro completo: {e}")


# ------------------- RUTA: LOGIN (usuario + contraseña) -------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        usuario    = (request.form.get('usuario') or '').strip()
        contrasena = (request.form.get('contrasena') or '').strip()

        if not (usuario and contrasena):
            return render_template('login.html', error="Completa usuario y contraseña.")

        conn = get_connection()
        row, cols = None, None
        try:
            with conn.cursor() as cursor:
                # Login por NOMBRE (usuario) + contraseña.
                # Si prefieres nombre+apellido, ajusta el WHERE.
                sql = """
                    SELECT id, nombre, apellido, correo, contrasena,
                           COALESCE(rol, 'estudiante') AS rol
                    FROM estudiantes1
                    WHERE LOWER(nombre)=LOWER(%s) AND contrasena=%s
                    LIMIT 1
                """
                cursor.execute(sql, (usuario, contrasena))
                row = cursor.fetchone()
                cols = [d[0] for d in (cursor.description or [])]
        except Exception as e:
            print(f"❌ Error en login(): {e}")

        if row:
            user = row if isinstance(row, dict) else dict(zip(cols, row))
            rol = (user.get('rol') or 'estudiante').strip().lower()
            if rol not in ('estudiante', 'docente', 'servicio'):
                rol = 'estudiante'
            user['rol'] = rol
            session['usuario'] = user
            return redirect(url_for('seleccion'))
        else:
            return render_template('login.html', error="Usuario o contraseña incorrectos.")
    return render_template('login.html')

@app.route('/registro', methods=['GET', 'POST'])
def registro():
    def _listar_docentes():
        conn = get_connection()
        filas = []
        try:
            with conn.cursor() as c:
                c.execute("""
                    SELECT id, nombre, apellido
                    FROM estudiantes1
                    WHERE LOWER(COALESCE(rol,''))='docente'
                    ORDER BY nombre, apellido
                """)
                filas = c.fetchall()
                # normaliza a dicts si el cursor no es dict
                if filas and not isinstance(filas[0], dict):
                    cols = [d[0] for d in (c.description or [])]
                    filas = [dict(zip(cols, r)) for r in filas]
        except Exception as e:
            print(f"[registro] error listando docentes: {e}")
        finally:
            try: conn.close()
            except: pass
        return filas

    if request.method == 'GET':
        if session.get('usuario'):
            return redirect(url_for('seleccion'))
        return render_template('registro.html', docentes=_listar_docentes())

    # POST
    rol        = (request.form.get('rol') or 'estudiante').strip().lower()
    nombre     = (request.form.get('nombre') or '').strip()
    apellido   = (request.form.get('apellido') or '').strip()
    correo     = (request.form.get('correo') or '').strip().lower()
    contrasena = (request.form.get('contrasena') or '').strip()

    # Campos por rol
    if rol == 'estudiante':
        carrera    = (request.form.get('carrera') or '').strip()
        semestre   = int(request.form.get('semestre') or 0)
        docente_id = request.form.get('docente_id') or ''  # ← NUEVO
    elif rol == 'docente':
        carrera    = (request.form.get('materia') or '').strip()  # guardamos en 'carrera'
        semestre   = 0
        docente_id = None
    else:  # servicio
        carrera    = ''
        semestre   = 0
        docente_id = None

    # Validaciones mínimas
    if not (nombre and apellido and correo and contrasena):
        return render_template('registro.html', error="Completa los campos obligatorios.", docentes=_listar_docentes())
    if rol == 'estudiante' and not docente_id:
        return render_template('registro.html', error="Selecciona un docente.", docentes=_listar_docentes())

    # Unicidad de correo e inserción
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM estudiantes1 WHERE correo=%s", (correo,))
            if cur.fetchone():
                return render_template('registro.html', error="Este correo ya está registrado.", docentes=_listar_docentes())

            # Opción A: columna docente_id en estudiantes1
            cur.execute("""
                INSERT INTO estudiantes1 (nombre, apellido, carrera, semestre, correo, contrasena, rol, docente_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, (nombre, apellido, carrera, semestre, correo, contrasena, rol,
                  int(docente_id) if (rol=='estudiante' and docente_id) else None))
            conn.commit()

            # --- Opción B (tabla aparte). Si usas la tabla estudiante_docente, descomenta:
            # if rol == 'estudiante' and docente_id:
            #     est_id = cur.lastrowid
            #     cur.execute("INSERT INTO estudiante_docente (estudiante_id, docente_id) VALUES (%s, %s)",
            #                 (est_id, int(docente_id)))
            #     conn.commit()

    except Exception as e:
        print(f"❌ Error en registro(): {e}")
        return render_template('registro.html', error="No se pudo crear la cuenta.", docentes=_listar_docentes())
    finally:
        try: conn.close()
        except: pass

    # Tras registrarse → ir a login
    return redirect(url_for('login'))


@app.route('/detener_abecedario')
def detener_abecedario():
    global tiempo_expirado
    tiempo_expirado = True
    return '', 204

@app.route('/logout')
def logout():
    session.pop('usuario', None)
    flash("Sesión cerrada.", "success")
    return redirect(url_for('index'))


# Cargar modelo
classifier = KeyPointClassifier()
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,  # ← CAMBIA ESTO A 2
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)


try:
    classifier_salud
except NameError:
    classifier_salud = KeyPointClassifier(model_path='model/keypoint_classifier/SALUD_model/salud.tflite')

# === ABC3: usar su TFLite dedicado ===
try:
    classifier_abc3
except NameError:
    classifier_abc3 = KeyPointClassifier(model_path=ABC3_TFLITE_PATH)

# === ABC2: usar su TFLite dedicado ===
try:
    classifier_abc2
except NameError:
    classifier_abc2 = KeyPointClassifier(model_path=ABC2_TFLITE_PATH)

classifier_abc3

# Leer etiquetas
with open("model/keypoint_classifier/ABC1_model/keypoint_classifier_label.csv", encoding="utf-8-sig") as f:
    labels = [line.strip() for line in f]

# Portada → nuevo landing con botones
@app.route('/')
def index():
    # (opcional) si ya está logueado, llévalo al menú:
    if session.get('usuario'):
        return redirect(url_for('seleccion'))
    return render_template('inicio.html')   # <- el landing (Welcome + botones)

# Mantén /inicio por compatibilidad si lo usabas en enlaces
@app.route('/inicio')
def inicio():
    return redirect(url_for('index'))

@app.route('/seleccion')
@login_required
def seleccion():
    u = session.get('usuario') or {}
    rol = (u.get('rol') or 'estudiante').lower() if isinstance(u, dict) else 'estudiante'
    return render_template('seleccion.html', rol=rol)



@app.route('/set_mode/<int:label>')
def set_label(label):
    global number, mode
    number = label
    mode = 1  # Modo de guardado
    return '', 204

@app.route('/start_training')
def start_training():
    global mode
    mode = 1  # Modo de guardado activado
    return '', 204



def logging_csv(number, mode, landmark_list, point_history_list):
    """
    Guarda UNA muestra en el CSV del grupo activo (capture_group) y
    valida contra el archivo de labels del mismo grupo.
    Luego resetea el grupo a 'default'.
    """
    global capture_group

    if mode == 0:
        return

    if mode == 1:
        # Labels y CSV según el grupo actual
        labs = load_labels_for(capture_group)
        csv_path = GROUP_CSVS.get(capture_group, KEYPOINT_CSV_PATH)

        if not (0 <= number < len(labs)):
            print(f"⚠️ Etiqueta {number} fuera de rango para grupo '{capture_group}' (len={len(labs)}). No se guarda.")
            capture_group = 'default'
            return

        ensure_file(csv_path)
        try:
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([number, *landmark_list])
            print(f"✅ Muestra guardada (clase {number}='{labs[number]}') en {os.path.basename(csv_path)}")
        except Exception as e:
            print(f"❌ Error al guardar en {csv_path}: {e}")
        finally:
            capture_group = 'default'  # ← IMPORTANTÍSIMO


def gen_frames():
    """Stream para ENTRENAR SEÑAS ESTÁTICAS (a CSV) con soporte de auto-captura y DOS MANOS.
       Ahora con predicción/labels por GRUPO (ABC1 vs ABC2) según capture_group o burst.target.
    """
    global number, mode, hands, burst_state, capture_group

    cap = cv.VideoCapture(0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv.flip(frame, 1)
            debug_image = copy.deepcopy(frame)
            h, w = debug_image.shape[:2]

            # --- Mediapipe ---
            image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            image.flags.writeable = True

            # Grupo activo para la PREVISUALIZACIÓN de etiquetas (ABC1 vs ABC2)
            group_for_preview = get_active_group_for_preview()

            # Para la ráfaga seguimos tomando features de la mano con mayor área (más estable)
            burst_feats = None
            etiquetas_detectadas = []

            if results and results.multi_hand_landmarks:
                # Mano "mayor" para la ráfaga
                hl_best = largest_hand(results.multi_hand_landmarks, w, h)
                lm_best = calc_landmark_list(debug_image, hl_best)
                burst_feats = pre_process_landmark(lm_best)

                # Parear landmarks con handedness si está
                try:
                    pairs = list(zip(results.multi_hand_landmarks, results.multi_handedness))
                except Exception:
                    pairs = [(hl, None) for hl in results.multi_hand_landmarks]

                for hand_landmarks, handedness in pairs:
                    brect = calc_bounding_rect(debug_image, hand_landmarks)
                    landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                    processed = pre_process_landmark(landmark_list)

                    # Dibuja landmarks
                    debug_image = draw_landmarks(debug_image, landmark_list)

                    # Lado (Left/Right) si está disponible
                    try:
                        side = handedness.classification[0].label  # 'Left' / 'Right'
                    except Exception:
                        side = ''

                    # === PREDICCIÓN por GRUPO (ABC1 o ABC2) ===
                    class_id, etiqueta = safe_predict_for(processed, group_for_preview)

                    tag = (etiqueta.upper() if etiqueta else f"ID {class_id}")
                    if side:
                        tag = f"{side}: {tag}"

                    etiquetas_detectadas.append(tag)
                    cv.putText(debug_image, tag, (brect[0], brect[1] - 10),
                               cv.FONT_HERSHEY_SIMPLEX, 1.0,
                               (0, 255, 0) if etiqueta else (0, 200, 255), 2)

                    # === Captura "tap" (una sola muestra) por GRUPO ===
                    # Se valida dentro de logging_csv() con el labels del grupo activo (capture_group)
                    if mode == 1 and number is not None and number >= 0:
                        logging_csv(number, 1, processed, [])
                        number = -1
                        mode = 0

            # Encabezado mostrando ambas manos si existen
            if etiquetas_detectadas:
                combo = " | ".join([t for t in etiquetas_detectadas])
                cv.putText(debug_image, f"Detectadas: {combo}", (10, 50),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

            # ========== AUTO-CAPTURA (burst) ==========
            def draw_bar(img, x, y, w, h, frac, color=(0, 200, 255)):
                frac = max(0.0, min(1.0, float(frac)))
                cv.rectangle(img, (x, y), (x + w, y + h), (100, 100, 100), 1)
                cv.rectangle(img, (x + 1, y + 1),
                             (x + 1 + int((w - 2) * frac), y + h - 1), color, -1)

            if burst_state['active']:
                now = time.time()
                if burst_state['t0'] is None:
                    burst_state['t0'] = now

                dt = now - burst_state['t0']
                if dt < burst_state['delay']:
                    # Cuenta regresiva
                    left = burst_state['delay'] - dt
                    cv.putText(debug_image, f"Auto-captura en {left:0.1f}s",
                               (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 2)
                    draw_bar(debug_image, 10, 100, 320, 18, dt / burst_state['delay'], (0, 215, 255))
                else:
                    # Capturando
                    done = burst_state['saved']; total = burst_state['count']
                    tgt  = (burst_state.get('target') or 'default')
                    cv.putText(debug_image, f"Auto-capturando: {done}/{total} (grupo: {tgt})",
                               (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    draw_bar(debug_image, 10, 100, 320, 18,
                             0 if total <= 0 else done / total, (0, 255, 0))

                    # Guardar a intervalo si hay mano/feats (usa la mano de mayor área)
                    if (burst_feats is not None and
                        (now - burst_state['last']) >= burst_state['interval'] and
                        done < total):
                        append_keypoint_row_to_csv(
                            burst_state['label'], burst_feats, target=tgt
                        )
                        burst_state['saved'] += 1
                        burst_state['last'] = now

                    # Terminar ráfaga
                    if burst_state['saved'] >= burst_state['count']:
                        burst_state.update({'active': False})
                        cv.putText(debug_image, "Listo ✓", (10, 130),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # === Overlay informativo del grupo/label a guardar (tap-capture) ===
            try:
                labs_now = load_labels_for(capture_group)
                if mode == 1 and number is not None and number >= 0 and number < len(labs_now):
                    txt = f"Guardando → Grupo: {capture_group} | Clase {number}: {labs_now[number]}"
                    cv.putText(debug_image, txt, (10, h - 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv.LINE_AA)
                else:
                    cv.putText(debug_image, f"Grupo activo (tap): {capture_group} | Preview: {group_for_preview}",
                               (10, h - 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1, cv.LINE_AA)
            except Exception:
                pass

            # Emitir frame
            _, buffer = cv.imencode('.jpg', debug_image)
            chunk = buffer.tobytes()
            try:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n')
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                break
    finally:
        try:
            cap.release()
        except:
            pass

@app.route('/set_group/<group>', methods=['POST'])
@role_required('servicio')
def set_group(group):
    global capture_group
    g = (group or 'default').strip().lower()
    if g not in GROUP_CSVS:
        return ("Grupo desconocido.", 400)
    capture_group = g
    return ('', 204)

# ------------------- RUTA: RESULTADOS (solo DOCENTES) -------------------
@app.route('/resultados')
@login_required
@role_required('docente')  # requiere el decorador que te pasé antes
def ver_resultados():
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            sql = """
                SELECT 
                    r.id              AS id,
                    e.nombre          AS nombre,
                    e.apellido        AS apellido,
                    r.puntaje         AS puntaje,
                    r.tiempo_espera   AS tiempo_espera,
                    r.bpm             AS bpm,
                    r.distancia       AS distancia,
                    r.fecha           AS fecha
                FROM registros_completos r
                INNER JOIN estudiantes1 e ON r.usuario_id = e.id
                ORDER BY r.fecha DESC
            """
            cursor.execute(sql)
            rows = cursor.fetchall()
            cols = [d[0] for d in (cursor.description or [])]

        # Normaliza a lista de dicts aunque el cursor no sea DictCursor
        if rows and not isinstance(rows[0], dict):
            registros = [dict(zip(cols, r)) for r in rows]
        else:
            registros = rows or []

        # Puntaje ponderado (evita división por 0 / None)
        for reg in registros:
            try:
                p = float(reg.get('puntaje') or 0)
                reg['puntaje_ponderado'] = round((p / 9.0) * 100.0, 2)
            except Exception:
                reg['puntaje_ponderado'] = 0.0

        return render_template("resultados.html", registros=registros)

    except Exception as e:
        print(f"❌ Error al obtener registros: {e}")
        return "Error al mostrar los resultados.", 500


@app.route('/valores_bio')
def valores_bio():
    return {"bpm": bpm_value, "distancia": distancia_value}

@app.route('/entrenar')
@login_required
@role_required('servicio')
def entrenar():
    return render_template('entrenar.html')


@app.route('/add_label', methods=['POST'])
@login_required
def add_label():
    """Agrega una nueva etiqueta (seña) al CSV de labels."""
    try:
        data = request.get_json(silent=True) or {}
        name = (data.get('name') or '').strip()
        if not name:
            return ("Nombre de seña vacío.", 400)
        if ',' in name:
            return ("El nombre no puede contener coma (,).", 400)

        with labels_lock:
            load_labels()
            # Evitar duplicados (case-insensitive)
            exists_idx = next((i for i, l in enumerate(labels) if l.lower() == name.lower()), None)
            if exists_idx is not None:
                return jsonify({'ok': True, 'index': exists_idx, 'labels': labels})

            with open(LABELS_PATH, 'a', encoding='utf-8-sig', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([name])

            load_labels()
            new_idx = len(labels) - 1

        return jsonify({'ok': True, 'index': new_idx, 'labels': labels})

    except Exception as e:
        return (f"Error al agregar etiqueta: {e}", 500)

@app.route('/capture_once/<int:label>', methods=['POST'])
@login_required
def capture_once(label):
    """
    Programa la captura de UNA muestra para la etiqueta dada.
    El guardado real sucede en gen_frames() en el siguiente frame procesado.
    """
    global number, mode
    load_labels()
    if not (0 <= label < len(labels)):
        return ("Etiqueta fuera de rango.", 400)
    number = label
    mode = 1
    return ('', 204)

@app.route('/reiniciar_abecedario_redirect', methods=['POST'])
@login_required
def reiniciar_abecedario_redirect():
    global reiniciar_flag, letra_idx
    reiniciar_flag = True
    letra_idx = 0
    session['letra_idx'] = 0
    return redirect(url_for('modulo_abecedario'))


#MODULO ABECEDARIO
letras_abecedario = ['a','b','c','d','e','f','g','h','i','k','l','m','n','ñ','o','p','q','r','s','t','u','v','w','x','y']

@app.route('/abecedario')
@login_required
@role_required('estudiante')
def modulo_abecedario():
    session['letra_idx'] = 0  # Reinicia desde la 'a'
    return render_template('abecedario.html', letra_actual=letras_abecedario[0])
# en app.py (o en un blueprint nuevo)
from flask import Blueprint, request, session
from stream_bridge import push_jpeg

if __name__ == '__main__':
    # Solo lanza Flask, no la cámara
    app.run(host="0.0.0.0", port=5000, debug=False)