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
from model import PointHistoryClassifier
from basededatos import get_connection
# --- NUEVO: utilidades para etiquetas estáticas (AÑADIR/LEER)fsafdffsdf ---
import threading
import time
import os
import requests


# === Estado Abecedario ===
abecedario_level = 1        # 1=Fácil, 2=Medio, 3=Difícil
lv3_ready_flag   = False    # “¿Listo?” del nivel 3
abecedario_state = {}       # estado que leerá el HTML vía /estado_letra


# === (NUEVO) Modelo opcional para letras1 (jo/ta) ===
LETRAS1_LABELS_PATH = 'model/keypoint_classifier/letras1_label.csv'
letras1_labels = []
classifier_letras1 = None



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

# Carpeta donde guardaremos las secuencias .npy para el LSTM (21 landmarks)
MOTION21_DIR = os.path.join('model', 'point_history_classifier', 'MP_Data_Motion')

# Crea la carpeta base si no existe
os.makedirs(MOTION21_DIR, exist_ok=True)

LABELS_PATH = 'model/keypoint_classifier/keypoint_classifier_label.csv'
PH_LABELS_PATH = 'model/point_history_classifier/point_history_classifier_label.csv'
KEYPOINT_CSV_PATH = 'model/keypoint_classifier/keypoint.csv'
POINT_HISTORY_CSV_PATH = 'model/point_history_classifier/point_history.csv'
LETRAS_SIN_MOV_LABELS_PATH = 'model/keypoint_classifier/letras_sin_mov_label.csv'
LETRAS1_LABELS_PATH        = 'model/keypoint_classifier/letras1_label.csv'

LETRAS_SIN_MOV_CSV = 'model/keypoint_classifier/letras_sin_mov.csv'
LETRAS1_CSV        = 'model/keypoint_classifier/letras1.csv'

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
SALUDOS_LABELS_PATH = 'model/keypoint_classifier/saludos_label.csv'
SALUD_LABELS_PATH   = 'model/keypoint_classifier/salud_label.csv' 
# Mapa de grupos -> archivo de labels
GROUP_LABELS = {
    'default': LABELS_PATH,           # ya existente
    'saludos': SALUDOS_LABELS_PATH, 
    'salud':   SALUD_LABELS_PATH,   
    'letras_sin_mov': LETRAS_SIN_MOV_LABELS_PATH,
    'letras1':        LETRAS1_LABELS_PATH, # nuevo archivo de labels
}

# (si no lo tienes aún) DATASETS DE KEYPOINTS por grupo
KEYPOINT_CSV_SALUDOS = 'model/keypoint_classifier/saludos.csv'
KEYPOINT_CSV_SALUD   = 'model/keypoint_classifier/salud.csv'    
GROUP_CSVS = {
    'default': KEYPOINT_CSV_PATH,
    'saludos': KEYPOINT_CSV_SALUDOS,
    'salud':   KEYPOINT_CSV_SALUD,  
    'letras_sin_mov': LETRAS_SIN_MOV_CSV,
    'letras1':        LETRAS1_CSV,  # <-- nuevo
}

# Grupo activo SOLO para la próxima captura (se resetea a 'default' tras guardar)
capture_group = 'default'

# Aviso una sola vez si hay desajuste modelo/labels
warned_label_mismatch = False

def build_basic_targets_from_letras_or_all():
    """
    Devuelve (names, idxs, missing):
      - names/idxs: la lista de objetivos para 'palabras básicas'
        (primero intenta con letras_abecedario; si no hay, usa todas las labels).
      - missing: letras que estaban en letras_abecedario pero no existen en labels.
    """
    load_labels()  # refresca por si agregaste nuevas
    lower_to_idx = { (lab or '').strip().lower(): i for i, lab in enumerate(labels) }

    names, idxs, missing = [], [], []
    ref = []
    try:
        # usa exactamente el listado del módulo abecedario (en orden)
        ref = [s.strip() for s in (letras_abecedario or []) if str(s).strip()]
    except NameError:
        ref = []

    if ref:
        for name in ref:
            key = name.lower()
            if key in lower_to_idx:
                i = lower_to_idx[key]
                names.append(labels[i])
                idxs.append(i)
            else:
                missing.append(name)

    # Fallback: si no hubo coincidencias, usar TODAS las labels
    if not names:
        names = [lab for lab in labels if lab]
        idxs = list(range(len(labels)))

    return names, idxs, missing


def ensure_file(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        # crea archivo vacío (sin encabezado)
        with open(path, 'a', encoding='utf-8-sig') as _:
            pass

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

# === PARÁMETROS DE CAPTURA DE MOVIMIENTO ===
MOTION_SEQ_SECONDS_DEFAULT = 5       # cada secuencia dura 5 s
MOTION_TARGET_FPS_DEFAULT   = 30     # 30 frames/seg
MOTION_TOTAL_SEQS_DEFAULT   = 30     # 30 secuencias
MOTION_WINDOW               = 16     # ventana para el CSV clásico (TFLite)
MOTION_HOP                  = 2      # salto entre ventanas (frames) para CSV

# === ESTADO CAPTURA MOVIMIENTO (21 landmarks) ===
motion_running = False
motion_cfg = {
    'label_idx': None,
    'seconds': MOTION_SEQ_SECONDS_DEFAULT,
    'fps': MOTION_TARGET_FPS_DEFAULT,
    'total_seqs': MOTION_TOTAL_SEQS_DEFAULT
}
motion_seq_id = 0
motion_saved = 0
motion_countdown_t0 = None
motion_record_t0 = None
motion_last_sample = 0.0
motion_frames = []  # lista de frames normalizados (cada frame: 42 floats = 21*2)
motion_tip_track = []  # lista (x,y) del índice en píxeles para CSV clásico


#utilidades pal movimiento
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def largest_hand(hands_list, img_w, img_h):
    """Devuelve la mano con mayor área (aprox) para estabilidad."""
    best = None; best_area = -1
    for hl in hands_list:
        xs = [int(lm.x * img_w) for lm in hl.landmark]
        ys = [int(lm.y * img_h) for lm in hl.landmark]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        area = max(1, (x1-x0)*(y1-y0))
        if area > best_area:
            best, best_area = hl, area
    return best

def extract_landmarks_xy(hl, img_w, img_h):
    """Devuelve np.array (21,2) en píxeles."""
    arr = np.zeros((21,2), dtype=np.float32)
    for i, lm in enumerate(hl.landmark):
        arr[i,0] = lm.x * img_w
        arr[i,1] = lm.y * img_h
    return arr

def normalize_21(arr_xy):
    """
    Normaliza 21×2 para ser invariante a traslación y escala:
    - restar muñeca (landmark 0)
    - escalar por el máximo rango (max(|dx|,|dy|) de la mano) para mantener proporción.
    Devuelve vector plano de 42 floats.
    """
    base = arr_xy[0].copy()
    rel = arr_xy - base
    scale = max(1e-6, np.max(np.abs(rel)))
    norm = rel / scale
    return norm.reshape(-1).astype(np.float32)

def write_motion_sequence_npy(label_name, seq_uid, frames_42):
    """
    Guarda la secuencia completa (T,42) en .npy dentro de MP_Data_Motion/<label>/<seq_uid>.npy
    """
    out_dir = os.path.join(MOTION21_DIR, label_name)
    ensure_dir(out_dir)
    np.save(os.path.join(out_dir, f'{seq_uid}.npy'), np.asarray(frames_42, dtype=np.float32))

def windows_from_tip_track(tip_track, img_w, img_h, label_idx):
    """
    Genera ventanas de 16 frames del índice (landmark 8) para el CSV clásico.
    Cada ventana -> [label_idx, x1,y1,...,x16,y16] normalizados como en tu pre_proceso.
    """
    out_rows = []
    # limpiar puntos inválidos
    pts = [(x,y) for (x,y) in tip_track if x>0 and y>0]
    if len(pts) < MOTION_WINDOW:
        return out_rows
    # normalización: relativo al primer punto de la ventana y dividido por w/h
    for i in range(0, len(pts)-MOTION_WINDOW+1, MOTION_HOP):
        win = pts[i:i+MOTION_WINDOW]
        bx, by = win[0]
        feats = []
        for (x,y) in win:
            feats.append((x-bx)/float(img_w))
            feats.append((y-by)/float(img_h))
        out_rows.append([label_idx] + feats)
    return out_rows

def append_rows_to_point_history_csv(rows):
    if not rows: return 0
    with open(POINT_HISTORY_CSV_PATH, 'a', newline='') as f:
        csv.writer(f).writerows(rows)
    return len(rows)

def load_labels():
    global labels
    with open(LABELS_PATH, encoding='utf-8-sig') as f:
        labels = [line.strip() for line in f if line.strip()]

def load_ph_labels():
    global ph_labels
    try:
        with open(PH_LABELS_PATH, encoding='utf-8-sig') as f:
            ph_labels = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        ph_labels = []


# Carga inicial
load_labels()
load_ph_labels()

# ====== MOVIMIENTO: labels dinámicas robustas ======
STOP_WORDS = {
    'stop', 'none', 'invalid', 'background', 'neutral',
    'no movimiento', 'no_movimiento', 'idle'
}

def get_motion_labels():
    """
    Devuelve (names, idxs) de ph_labels.
    - Si la etiqueta 0 es "neutra" (según STOP_WORDS), se omite.
    - Si no lo es, se incluye también el índice 0.
    """
    load_ph_labels()
    names, idxs = [], []
    if not ph_labels:
        return names, idxs

    for i, name in enumerate(ph_labels):
        n = (name or '').strip()
        if not n:
            continue
        if i == 0 and n.lower() in STOP_WORDS:
            # omite solo si es realmente "neutra"
            continue
        names.append(n)
        idxs.append(i)
    return names, idxs

# Instancia del clasificador TFLite de movimiento (trayectorias)
try:
    phc 
except NameError:
    phc = PointHistoryClassifier(
        model_path='model/point_history_classifier/point_history_classifier.tflite',
        score_th=0.5,
        invalid_value=0,
        num_threads=1
    )

def get_word_labels():
    """Devuelve (nombres, indices) de labels con idx >= WORDS_START_IDX."""
    load_labels()  # por si agregaste nuevas
    names, idxs = [], []
    for i, name in enumerate(labels):
        if i >= WORDS_START_IDX:
            names.append(name)
            idxs.append(i)
    return names, idxs


current_word_state = {
    'objetivo': '',   # palabra objetivo (string)
    'pred': '',       # última predicción (string)
    'match': False,   # coincide objetivo/pred
    'updated_at': 0.0 # timestamp del último update
}

# ====== PALABRAS BÁSICAS (SECUENCIA ESTÁTICA) ======

# Sólo palabras desde esta etiqueta hacia adelante
WORDS_START_IDX = 9

palabras_basicas = [
    'te quiero'
]
palabra_idx = 0
reiniciar_palabras_flag = False

number = -1
mode = 0
tiempo_expirado = False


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



def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_array = np.empty((0, 2), int)

    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)

        landmark_point = [np.array((landmark_x, landmark_y))]

        landmark_array = np.append(landmark_array, landmark_point, axis=0)

    x, y, w, h = cv.boundingRect(landmark_array)

    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_point = []

    # Keypoint
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        # landmark_z = landmark.z

        landmark_point.append([landmark_x, landmark_y])

    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]

        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

    # Convert to a one-dimensional list
    temp_landmark_list = list(
        itertools.chain.from_iterable(temp_landmark_list))

    # Normalization
    max_value = max(list(map(abs, temp_landmark_list)))

    def normalize_(n):
        return n / max_value

    temp_landmark_list = list(map(normalize_, temp_landmark_list))

    return temp_landmark_list


def pre_process_point_history(image, point_history):
    image_width, image_height = image.shape[1], image.shape[0]

    temp_point_history = copy.deepcopy(point_history)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, point in enumerate(temp_point_history):
        if index == 0:
            base_x, base_y = point[0], point[1]

        temp_point_history[index][0] = (temp_point_history[index][0] -
                                        base_x) / image_width
        temp_point_history[index][1] = (temp_point_history[index][1] -
                                        base_y) / image_height

    # Convert to a one-dimensional list
    temp_point_history = list(
        itertools.chain.from_iterable(temp_point_history))

    return temp_point_history


def logging_csv(number, mode, landmark_list, point_history_list):
    """
    mode=0: no hace nada
    mode=1: guarda keypoints estáticos en keypoint.csv (usa len(labels))
    mode=2: guarda trayectorias en point_history.csv (usa len(ph_labels))
    """
    try:
        if mode == 0 or number is None or number < 0:
            return

        if mode == 1:
            max_id = len(labels) - 1
            if number > max_id:
                print(f"⚠️ Etiqueta estática {number} fuera de rango (max {max_id}). No se guarda.")
                return
            with open(KEYPOINT_CSV_PATH, 'a', newline='') as f:
                csv.writer(f).writerow([number, *landmark_list])
            print(f"✅ Muestra estática guardada (clase {number}).")

        elif mode == 2:
            max_id = len(ph_labels) - 1
            if max_id < 0 or number > max_id:
                print("⚠️ No hay etiquetas dinámicas o índice fuera de rango. No se guarda.")
                return
            with open(POINT_HISTORY_CSV_PATH, 'a', newline='') as f:
                csv.writer(f).writerow([number, *point_history_list])
            print(f"✅ Muestra dinámica guardada (clase {number}).")

    except Exception as e:
        print(f"❌ Error en logging_csv: {e}")



def draw_landmarks(image, landmark_point):
    if len(landmark_point) > 0:
        # Thumb
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (255, 255, 255), 2)

        # Index finger
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (255, 255, 255), 2)

        # Middle finger
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (255, 255, 255), 2)

        # Ring finger
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (255, 255, 255), 2)

        # Little finger
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (255, 255, 255), 2)

        # Palm
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (255, 255, 255), 2)

    # Key Points
    for index, landmark in enumerate(landmark_point):
        if index == 0:  # 手首1
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 1:  # 手首2
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 2:  # 親指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 3:  # 親指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 4:  # 親指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 5:  # 人差指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 6:  # 人差指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 7:  # 人差指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 8:  # 人差指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 9:  # 中指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 10:  # 中指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 11:  # 中指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 12:  # 中指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 13:  # 薬指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 14:  # 薬指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 15:  # 薬指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 16:  # 薬指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 17:  # 小指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 18:  # 小指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 19:  # 小指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 20:  # 小指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)

    return image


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

# Estado (devuelve el dict que tu gen_frames_abecedario va actualizando)
abecedario_state = {"level":1,"idx":0,"total":0,"current":"","level_done":False,
                    "show_refs":True,"waiting_ready":False,"left":None,"score":None}


# Cambiar nivel (1->2->3 en bucle)
abecedario_level = 1
@app.route('/abecedario/next_level', methods=['POST'])
@login_required
@role_required('estudiante')
def abecedario_next_level():
    global abecedario_level
    abecedario_level = 1 if abecedario_level >= 3 else (abecedario_level + 1)
    return ('',204)

# Botón ¿Listo? para LVL3
lv3_ready_flag = False
@app.route('/abecedario/ready', methods=['POST'])
@login_required
@role_required('estudiante')
def abecedario_ready():
    global lv3_ready_flag
    lv3_ready_flag = True
    return ('',204)



@app.route("/salud")
def pagina_salud():
    # Renderiza el HTML de solo visualización (el que te pasé antes)
    return render_template("salud.html")

# --- STREAM: SALUD ---
@app.route('/video_salud')
def video_salud():
    # Sirve el MJPEG generado por tu gen_frames_salud()
    return Response(gen_frames_salud(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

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


@app.route('/saludos')
@login_required
@role_required('estudiante')
def pagina_saludos():
    return render_template('saludos.html')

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


@app.route('/video_saludos')
@login_required
@role_required('estudiante')   # o 'servicio' si prefieres
def video_saludos():
    return Response(gen_frames_saludos(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed')
@login_required
@role_required('servicio')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/palabras_movimiento')
@login_required
@role_required('estudiante')
def modulo_palabras_movimiento():
    # Ya no hacemos validación aquí; la página se encarga de avisarte si faltan labels
    return render_template('palabras_movimiento.html')

@app.route('/video_palabras_movimiento')
@login_required
@role_required('estudiante')
def video_palabras_movimiento():
    return Response(gen_frames_palabras_movimiento(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/ph_labels')
@login_required
@role_required('servicio')
def get_ph_labels_route():
    load_ph_labels()
    return {'labels': ph_labels, 'count': len(ph_labels)}

@app.route('/add_ph_label', methods=['POST'])
@login_required
@role_required('servicio')
def add_ph_label():
    data = request.get_json(silent=True) or {}
    name = (data.get('name') or '').strip()
    if not name: return ("Nombre vacío.", 400)
    if ',' in name: return ("No uses coma (,).", 400)
    load_ph_labels()
    if any(name.lower()==n.lower() for n in ph_labels):
        return jsonify({'ok':True,'index':ph_labels.index(name),'labels':ph_labels})
    with open(PH_LABELS_PATH,'a',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerow([name])
    load_ph_labels()
    return jsonify({'ok':True,'index':len(ph_labels)-1,'labels':ph_labels})

@app.route('/start_motion21', methods=['POST'])
@login_required
@role_required('servicio')
def start_motion21():
    """
    JSON: {label_idx:int, seconds:int=5, fps:int=30, total_seqs:int=30}
    Prepara la próxima sesión de captura (con cuenta regresiva de 3 s en el stream).
    """
    global motion_running, motion_cfg, motion_saved, motion_seq_id
    global motion_countdown_t0, motion_record_t0, motion_last_sample
    global motion_frames, motion_tip_track

    load_ph_labels()
    data = request.get_json(silent=True) or {}
    li  = int(data.get('label_idx', -1))
    sec = int(data.get('seconds', MOTION_SEQ_SECONDS_DEFAULT))
    fps = int(data.get('fps', MOTION_TARGET_FPS_DEFAULT))
    n   = int(data.get('total_seqs', MOTION_TOTAL_SEQS_DEFAULT))

    if not (0 <= li < len(ph_labels)):
        return ("label_idx fuera de rango", 400)

    motion_cfg = {'label_idx': li, 'seconds': sec, 'fps': fps, 'total_seqs': n}
    motion_saved = 0
    motion_seq_id = int(time.time())  # base para los UID
    motion_countdown_t0 = None
    motion_record_t0 = None
    motion_last_sample = 0.0
    motion_frames = []
    motion_tip_track = []
    motion_running = True
    return ('', 204)

@app.route('/video_entrenar_mov21')
@login_required
@role_required('servicio')
def video_entrenar_mov21():
    return Response(gen_frames_entrenar_mov21(), mimetype='multipart/x-mixed-replace; boundary=frame')

def gen_frames_entrenar_mov21():
    """
    - Cuenta regresiva de 3 s
    - Graba 'seconds' a 'fps' (sampleando por tiempo) los 21 landmarks normalizados (T x 42)
    - También guarda el track del índice (8) para generar ventanas al CSV clásico (point_history.csv)
    - Repite hasta completar 'total_seqs'
    """
    global hands, motion_running, motion_cfg, motion_saved, motion_seq_id
    global motion_countdown_t0, motion_record_t0, motion_last_sample
    global motion_frames, motion_tip_track

    cap = cv.VideoCapture(0)
    countdown_s = 3
    img_w = img_h = 1

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv.flip(frame, 1)
        debug = frame.copy()
        img_h, img_w = debug.shape[:2]

        # MediaPipe
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB); rgb.flags.writeable = False
        results = hands.process(rgb); rgb.flags.writeable = True

        now = time.time()

        # Cabecera UI
        cv.putText(debug, "ENTRENAR MOVIMIENTO (21 landmarks)", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,0), 2)

        if not motion_running:
            cv.putText(debug, "Selecciona etiqueta y pulsa Empezar", (10, 60),
                       cv.FONT_HERSHEY_SIMPLEX, 0.75, (0,215,255), 2)
        else:
            # Si ya completamos todas las secuencias
            if motion_saved >= motion_cfg['total_seqs']:
                cv.putText(debug, f"Listo: {motion_saved}/{motion_cfg['total_seqs']} secuencias guardadas.",
                           (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            else:
                # 1) Esperar mano y arrancar cuenta regresiva
                if motion_countdown_t0 is None:
                    if results.multi_hand_landmarks:
                        motion_countdown_t0 = now
                        motion_frames = []
                        motion_tip_track = []
                        motion_record_t0 = None
                        motion_last_sample = 0.0
                        cv.putText(debug, "Preparado...", (10, 60),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                    else:
                        cv.putText(debug, "Acerca la mano para iniciar...", (10, 60),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,215,255), 2)
                else:
                    # hay mano; contamos 3..2..1
                    left = countdown_s - (now - motion_countdown_t0)
                    if left > 0:
                        cv.putText(debug, f"Comenzando en {left:0.1f}s", (10, 60),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                    else:
                        # 2) Grabar
                        if motion_record_t0 is None:
                            motion_record_t0 = now
                            motion_last_sample = 0.0
                            motion_frames = []
                            motion_tip_track = []

                        elapsed = now - motion_record_t0
                        remaining = max(0.0, motion_cfg['seconds'] - elapsed)
                        cv.putText(debug, f"Grabando {ph_labels[motion_cfg['label_idx']]} | Restante {remaining:0.1f}s "
                                          f"({motion_saved+1}/{motion_cfg['total_seqs']})",
                                   (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,0), 2)
                        pct = min(1.0, elapsed / motion_cfg['seconds'])
                        cv.rectangle(debug, (10, 80), (10+int(pct*300), 100), (0,255,0), -1)

                        # extraer landmarks de la mano "mayor"
                        if results.multi_hand_landmarks:
                            hl = largest_hand(results.multi_hand_landmarks, img_w, img_h)
                            # dibujar para feedback
                            landmark_list = calc_landmark_list(debug, hl)
                            debug = draw_landmarks(debug, landmark_list)

                            # samplear a FPS objetivo
                            need_dt = 1.0 / max(1, motion_cfg['fps'])
                            if motion_last_sample == 0.0 or (now - motion_last_sample) >= need_dt:
                                arr_xy = extract_landmarks_xy(hl, img_w, img_h)
                                # guardar normalizados (42 floats)
                                motion_frames.append( normalize_21(arr_xy) )
                                # track del índice (8) para CSV clásico
                                ix = int(arr_xy[8,0]); iy = int(arr_xy[8,1])
                                motion_tip_track.append((ix, iy))
                                motion_last_sample = now

                        # 3) Termina esta secuencia
                        if elapsed >= motion_cfg['seconds']:
                            # UID para esta seq
                            motion_seq_id += 1
                            uid = f'{motion_seq_id}'
                            label_name = ph_labels[motion_cfg['label_idx']]

                            # a) guardar LSTM (.npy) T x 42
                            write_motion_sequence_npy(label_name, uid, motion_frames)

                            # b) generar ventanas del índice p/ CSV clásico
                            rows = windows_from_tip_track(motion_tip_track, img_w, img_h, motion_cfg['label_idx'])
                            nrows = append_rows_to_point_history_csv(rows)

                            motion_saved += 1
                            # reset para próxima secuencia
                            motion_countdown_t0 = None
                            motion_record_t0 = None
                            motion_last_sample = 0.0
                            motion_frames = []
                            motion_tip_track = []
                            # mensaje
                            cv.putText(debug, f"Secuencia guardada: .npy y {nrows} ventanas CSV",
                                       (10, 120), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # emitir frame
        _, buf = cv.imencode('.jpg', debug)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

    cap.release()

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


# ------------------- RUTA: LOGIN (con rol robusto) -------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        correo = (request.form.get('correo') or '').strip().lower()
        contrasena = request.form.get('contrasena') or ''

        conn = get_connection()
        row = None
        cols = None
        try:
            with conn.cursor() as cursor:
                # Trae rol y asegura default desde SQL por si está NULL
                sql = """
                    SELECT id, nombre, apellido, correo, contrasena,
                           COALESCE(rol, 'estudiante') AS rol
                    FROM estudiantes1
                    WHERE correo=%s AND contrasena=%s
                    LIMIT 1
                """
                cursor.execute(sql, (correo, contrasena))
                row = cursor.fetchone()
                # Si el cursor NO es dict, necesitaremos los nombres de columnas
                cols = [d[0] for d in (cursor.description or [])]
        except Exception as e:
            print(f"❌ Error en login(): {e}")

        if row:
            # Unificar a dict independientemente del tipo de cursor
            if isinstance(row, dict):
                user = row
            else:
                try:
                    user = dict(zip(cols, row))
                except Exception:
                    # Fallback mínimo por si no hay description
                    user = {
                        'id': row[0] if len(row) > 0 else None,
                        'nombre': row[1] if len(row) > 1 else '',
                        'apellido': row[2] if len(row) > 2 else '',
                        'correo': row[3] if len(row) > 3 else '',
                        'contrasena': row[4] if len(row) > 4 else '',
                        'rol': (row[5] if len(row) > 5 else 'estudiante')
                    }

            # Normaliza rol y asegura default válido
            rol = (user.get('rol') or 'estudiante').strip().lower()
            if rol not in ('estudiante', 'docente', 'servicio'):
                rol = 'estudiante'
            user['rol'] = rol

            session['usuario'] = user
            return redirect(url_for('seleccion'))  # redirige al menú por rol
        else:
            return render_template('login.html', error="Correo o contraseña incorrectos")

    return render_template('login.html')



@app.route('/registro', methods=['GET', 'POST'])
def registro():
    if request.method == 'POST':
        nombre     = (request.form.get('nombre') or '').strip()
        apellido   = (request.form.get('apellido') or '').strip()
        carrera    = (request.form.get('carrera') or '').strip()
        semestre   = int(request.form.get('semestre') or 0)
        correo     = (request.form.get('correo') or '').strip().lower()
        contrasena = request.form.get('contrasena') or ''
        # NEW: rol desde el formulario (default estudiante)
        rol        = (request.form.get('rol') or 'estudiante').strip().lower()

        # Acepta solo estos tres
        ROLES_VALIDOS = {'estudiante', 'docente', 'servicio'}
        if rol not in ROLES_VALIDOS:
            rol = 'estudiante'  # fallback seguro

        if not (nombre and apellido and carrera and semestre and correo and contrasena):
            return render_template('registro.html', error="Completa todos los campos requeridos.")

        conn = get_connection()
        with conn.cursor() as cursor:
            # ¿correo ya existe?
            cursor.execute("SELECT id FROM estudiantes1 WHERE correo=%s", (correo,))
            existente = cursor.fetchone()
            if existente:
                return render_template('registro.html', error="Este correo ya está registrado.")

            # Inserta con ROL
            cursor.execute("""
                INSERT INTO estudiantes1 (nombre, apellido, carrera, semestre, correo, contrasena, rol)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (nombre, apellido, carrera, semestre, correo, contrasena, rol))
            conn.commit()

        # Puedes mandarlo directo al login o loguearlo y enviarlo a selección
        # return redirect(url_for('login'))
        # Autologin opcional:
        session['usuario'] = {
            'nombre': nombre, 'apellido': apellido, 'correo': correo,
            'rol': rol
        }
        return redirect(url_for('seleccion'))

    return render_template('registro.html')



@app.route('/detener_abecedario')
def detener_abecedario():
    global tiempo_expirado
    tiempo_expirado = True
    return '', 204

@app.route('/ver_registros_abecedario')
@login_required
@role_required('docente','estudiante')  # estudiantes pueden ver su historial si quieres
def ver_registros_abecedario():
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            if ABECEDARIO_SIN_BIO:
                cursor.execute("""
                    SELECT id, nombre, apellido, puntaje, fecha
                    FROM registros_abecedario1
                    ORDER BY fecha DESC
                """)
            else:
                cursor.execute("""
                    SELECT id, nombre, apellido, bpm, distancia, puntaje, fecha
                    FROM registros_abecedario1
                    ORDER BY fecha DESC
                """)
            registros = cursor.fetchall()

        # pasa el flag a la vista para ocultar columnas
        return render_template(
            "tabla_abecedario.html",
            registros=registros,
            sin_bio=ABECEDARIO_SIN_BIO
        )
    except Exception as e:
        print("❌ Error al obtener registros del abecedario:", e)
        return "Error al mostrar los registros."

# ===== CRUD ABECEDARIO (sólo DOCENTES) =====

@app.route('/ab/list')
@login_required
@role_required('docente')
def ab_list():
    conn = get_connection()
    with conn.cursor() as c:
        if ABECEDARIO_SIN_BIO:
            c.execute("SELECT id, nombre, apellido, puntaje, fecha FROM registros_abecedario1 ORDER BY fecha DESC")
        else:
            c.execute("SELECT id, nombre, apellido, bpm, distancia, puntaje, fecha FROM registros_abecedario1 ORDER BY fecha DESC")
        data = c.fetchall()
    return render_template('crud_abecedario_list.html', registros=data, sin_bio=ABECEDARIO_SIN_BIO)

@app.route('/ab/new', methods=['GET','POST'])
@login_required
@role_required('docente')
def ab_list_new():
    if request.method == 'POST':
        nombre    = request.form.get('nombre','').strip()
        apellido  = request.form.get('apellido','').strip()
        puntaje   = int(request.form.get('puntaje','0') or 0)
        bpm       = request.form.get('bpm') if not ABECEDARIO_SIN_BIO else None
        distancia = request.form.get('distancia') if not ABECEDARIO_SIN_BIO else None

        conn = get_connection()
        with conn.cursor() as c:
            if ABECEDARIO_SIN_BIO:
                c.execute("""INSERT INTO registros_abecedario1 (nombre,apellido,puntaje)
                             VALUES (%s,%s,%s)""", (nombre, apellido, puntaje))
            else:
                c.execute("""INSERT INTO registros_abecedario1 (nombre,apellido,bpm,distancia,puntaje)
                             VALUES (%s,%s,%s,%s,%s)""",
                          (nombre, apellido, bpm, distancia, puntaje))
            conn.commit()
            try:
                new_id = c.lastrowid
            except Exception:
                c.execute("SELECT LAST_INSERT_ID()")
                new_id = (c.fetchone() or [None])[0]

        if _is_fetch():
            r = _fetch_registro_abecedario(new_id)
            html = render_template('_fila_abecedario.html', r=r, sin_bio=ABECEDARIO_SIN_BIO)
            return jsonify(ok=True, id=new_id, html=html)

        return redirect(url_for('ab_list'))

    return render_template('crud_abecedario_form.html', sin_bio=ABECEDARIO_SIN_BIO, registro=None)


@app.route('/ab/<int:rid>/edit', methods=['GET','POST'])
@login_required
@role_required('docente')
def ab_list_edit(rid):
    if request.method == 'POST':
        nombre    = request.form.get('nombre','').strip()
        apellido  = request.form.get('apellido','').strip()
        puntaje   = int(request.form.get('puntaje','0') or 0)

        if ABECEDARIO_SIN_BIO:
            sql = "UPDATE registros_abecedario1 SET nombre=%s, apellido=%s, puntaje=%s WHERE id=%s"
            params = (nombre, apellido, puntaje, rid)
        else:
            bpm       = request.form.get('bpm')
            distancia = request.form.get('distancia')
            sql = """UPDATE registros_abecedario1
                     SET nombre=%s, apellido=%s, bpm=%s, distancia=%s, puntaje=%s
                     WHERE id=%s"""
            params = (nombre, apellido, bpm, distancia, puntaje, rid)

        conn = get_connection()
        with conn.cursor() as c:
            c.execute(sql, params)
            conn.commit()

        if _is_fetch():
            r = _fetch_registro_abecedario(rid)
            html = render_template('_fila_abecedario.html', r=r, sin_bio=ABECEDARIO_SIN_BIO)
            return jsonify(ok=True, id=rid, html=html)

        return redirect(url_for('ab_list'))

    # GET para formularios normales
    conn = get_connection()
    with conn.cursor() as c:
        c.execute("SELECT * FROM registros_abecedario1 WHERE id=%s", (rid,))
        reg = c.fetchone()
        if not reg:
            return "Registro no encontrado", 404
    return render_template('crud_abecedario_form.html', sin_bio=ABECEDARIO_SIN_BIO, registro=reg)


@app.route('/ab/<int:rid>/delete', methods=['POST'])
@login_required
@role_required('docente')
def ab_list_delete(rid):
    conn = get_connection()
    with conn.cursor() as c:
        c.execute("DELETE FROM registros_abecedario1 WHERE id=%s", (rid,))
        conn.commit()

    if _is_fetch():
        return jsonify(ok=True, id=rid)

    return redirect(url_for('ab_list'))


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
    if isinstance(row, dict):
        return row
    # Cursor por tuplas → dict
    return dict(zip(cols, row))

# ------------------- GUARDAR RESULTADOS ABECEDARIO -------------------
# Requiere que arriba en tu archivo tengas:
# ABECEDARIO_SIN_BIO = True   # True = no guarda BPM/Distancia
#
# (Opcional) restringir por rol:
# @role_required('estudiante')    # o ('estudiante','docente') si el docente también registra
@app.route('/guardar_resultados_abecedario', methods=['POST'])
@login_required
@role_required('estudiante')
def guardar_resultados_abecedario():
    try:
        u = session.get('usuario') or {}
        nombre = (u.get('nombre') or '').strip()
        apellido = (u.get('apellido') or '').strip()
        if not nombre or not apellido:
            return "Faltan datos de usuario en sesión (nombre/apellido).", 400

        # 1) intenta tomar del formulario (hidden)
        puntaje = request.form.get('puntaje', '').strip()

        # 2) si no vino en el form, usa el último de sesión (LVL 3)
        if not puntaje:
            puntaje = session.get('abecedario_last_score', 100)

        # normaliza a int
        puntaje = int(round(float(puntaje)))

        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("""
                INSERT INTO registros_abecedario1 (nombre, apellido, puntaje)
                VALUES (%s, %s, %s)
            """, (nombre, apellido, puntaje))
            conn.commit()

        return redirect(url_for('ver_registros_abecedario'))

    except Exception as e:
        print(f"❌ Error al guardar resultados del abecedario: {e}")
        return "Error al guardar los resultados.", 500



@app.route('/logout')
def logout():
    session.pop('usuario', None)
    return redirect(url_for('login'))


# Cargar modelo
classifier = KeyPointClassifier()
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,  # ← CAMBIA ESTO A 2
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Leer etiquetas
with open("model/keypoint_classifier/keypoint_classifier_label.csv", encoding="utf-8-sig") as f:
    labels = [line.strip() for line in f]

@app.route('/')
def index():
    return redirect(url_for('inicio'))

@app.route('/inicio')
def inicio():
    return render_template('inicio.html')  # Carga la página de inicio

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


# Elimina/ignora la lista fija:
# palabras_basicas = ['hola', 'gracias', ...]

@app.route('/palabras_basicas')
@login_required
@role_required('estudiante')
def modulo_palabras_basicas():
    names, _, _ = build_basic_targets_from_letras_or_all()
    session['palabra_idx'] = 0
    return render_template('palabras_basicas.html', palabra_actual=names[0] if names else '')


@app.route('/video_palabras_basicas')
@login_required
@role_required('estudiante')
def video_palabras_basicas():
    return Response(gen_frames_palabras_basicas(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/reiniciar_palabras_basicas_redirect', methods=['POST'])
@login_required
@role_required('estudiante')
def reiniciar_palabras_basicas_redirect():
    global reiniciar_palabras_flag, palabra_idx
    reiniciar_palabras_flag = True
    palabra_idx = 0
    session['palabra_idx'] = 0
    return redirect(url_for('modulo_palabras_basicas'))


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
    """Stream para ENTRENAR SEÑAS ESTÁTICAS (a CSV) con soporte de auto-captura y DOS MANOS."""
    global number, mode, hands, burst_state, labels, capture_group  # ← incluye capture_group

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

            # Para la ráfaga seguimos tomando features de la mano con mayor área (más estable)
            burst_feats = None
            letras_detectadas = []

            if results.multi_hand_landmarks:
                # Mano "mayor" para la ráfaga
                hl_best = largest_hand(results.multi_hand_landmarks, w, h)
                lm_best = calc_landmark_list(debug_image, hl_best)
                burst_feats = pre_process_landmark(lm_best)

                # Recorrer ambas manos (si hay) con handedness cuando esté disponible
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
                    side = ''
                    try:
                        side = handedness.classification[0].label  # 'Left' / 'Right'
                    except Exception:
                        side = ''

                    # Predicción segura (evita IndexError)
                    class_id, letra = safe_predict_label(processed)

                    tag = (letra.upper() if letra else f"ID {class_id}")
                    if side:
                        tag = f"{side}: {tag}"

                    letras_detectadas.append(tag)
                    cv.putText(debug_image, tag, (brect[0], brect[1] - 10),
                               cv.FONT_HERSHEY_SIMPLEX, 1.0,
                               (0, 255, 0) if letra else (0, 200, 255), 2)

                    # === Captura "tap" (una sola muestra) **INDEPENDIENTE del len(labels) global** ===
                    # Se valida internamente contra el archivo de labels del grupo activo en logging_csv()
                    if mode == 1 and number is not None and number >= 0:
                        logging_csv(number, 1, processed, [])
                        number = -1
                        mode = 0

            # Encabezado combo (muestra ambas manos si existen)
            if letras_detectadas:
                combo = " | ".join([t for t in letras_detectadas])
                cv.putText(debug_image, f"Detectadas: {combo}", (10, 50),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

            # ========== AUTO-CAPTURA: overlay y guardado ==========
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
                    cv.putText(debug_image, f"Auto-capturando: {done}/{total}",
                               (10, 90), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    draw_bar(debug_image, 10, 100, 320, 18,
                             0 if total <= 0 else done / total, (0, 255, 0))

                    # Guardar a intervalo si hay mano/feats (usa la mano de mayor área)
                    if (burst_feats is not None and
                        (now - burst_state['last']) >= burst_state['interval'] and
                        done < total):
                        append_keypoint_row_to_csv(
                            burst_state['label'], burst_feats, target=burst_state['target']
                        )
                        burst_state['saved'] += 1
                        burst_state['last'] = now

                    # Terminar
                    if burst_state['saved'] >= burst_state['count']:
                        burst_state.update({'active': False})
                        cv.putText(debug_image, "Listo ✓", (10, 130),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # === Overlay informativo del grupo y etiqueta programada (útil para letras_sin_mov/letras1) ===
            try:
                labs_now = load_labels_for(capture_group)
                if mode == 1 and number is not None and number >= 0 and number < len(labs_now):
                    txt = f"Guardando → Grupo: {capture_group} | Clase {number}: {labs_now[number]}"
                    cv.putText(debug_image, txt, (10, h - 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv.LINE_AA)
                else:
                    cv.putText(debug_image, f"Grupo activo: {capture_group}", (10, h - 20),
                               cv.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1, cv.LINE_AA)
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

@app.route('/estado_letra')
@login_required
def estado_letra():
    global abecedario_state, abecedario_level
    # valores por defecto si aún no hay estado publicado
    default = {
        "level": int(abecedario_level) if isinstance(abecedario_level, (int, str)) else 1,
        "idx": 0,
        "total": 0,
        "current": "",
        "level_done": False,
        "show_refs": True,       # el HTML decide si muestra panel de referencia
        "waiting_ready": False,  # true en L3 hasta pulsar “¿Listo?”
        "left": None,            # tiempo restante (solo L3)
        "score": None,           # puntaje (solo L3)
    }
    try:
        st = dict(default)
        st.update(abecedario_state or {})
    except Exception:
        st = default
    return jsonify(st)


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

@app.route('/examen')
@login_required
@role_required('estudiante')
def modo_examen():
    session['letra_examen_idx'] = 0  # para reiniciar desde A
    return render_template('examen.html')

@app.route('/video_examen')
@login_required
@role_required('estudiante')
def video_examen():
    return Response(gen_frames_examen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_abecedario')
@login_required
@role_required('estudiante')
def video_abecedario():
    return Response(gen_frames_abecedario(), mimetype='multipart/x-mixed-replace; boundary=frame')


def gen_frames_abecedario():
    """
    Abecedario SOLO con keypoint.csv (sin letras1, sin 'jo/ta') y SIN referencias en el frame.

    Niveles:
      LVL 1 (Fácil):   orden a..i, hold ≥3s, al terminar: level_done=True
      LVL 2 (Medio):   shuffle, hold ≥3s, al terminar: level_done=True
      LVL 3 (Examen):  shuffle, sin refs, botón ¿Listo?, 5s por letra con hold≥3s.
                       Autoguardado al terminar (puntaje sobre 100) directo a registros_abecedario1.
    """
    import time, random
    import numpy as np
    from collections import deque, Counter
    from flask import session

    # === Globals esperados en tu app ===
    global classifier, hands, labels
    global abecedario_level, lv3_ready_flag
    global abecedario_state

    # ====== CONFIG ======
    HOLD_SEC = 1.0              # segundos sosteniendo “correcto”
    WIN_VOTES = 7               # ventana de votos
    VOTOS_MIN = 4               # votos mínimos para fijar class winner
    LV3_PER_LETTER_SEC = 5.0    # examen: tiempo por letra

    # ====== Helper: AUTOGUARDADO (LVL 3) ======
    def _auto_guardar_lv3(score_value: float):
        """
        Guardar directo en registros_abecedario1:
        (nombre, apellido, puntaje) usando el usuario de la sesión.
        """
        try:
            u = session.get('usuario') or {}
            nombre = (u.get('nombre') or '').strip()
            apellido = (u.get('apellido') or '').strip()
            if not (nombre and apellido):
                return False, "Faltan nombre/apellido en sesión"

            puntaje_int = int(round(score_value))

            conn = get_connection()
            with conn.cursor() as c:
                c.execute(
                    "INSERT INTO registros_abecedario1 (nombre, apellido, puntaje) VALUES (%s, %s, %s)",
                    (nombre, apellido, puntaje_int)
                )
                conn.commit()
            return True, None
        except Exception as e:
            return False, str(e)

    # ====== leer nivel / ready ======
    try:
        _level = int(abecedario_level)
    except Exception:
        _level = 1

    # ====== 1) Cargar labels del CSV principal ======
    load_labels()  # refresca 'labels' desde keypoint.csv
    main_labels = [(s or '').strip() for s in labels if (s or '').strip()]

    # letras objetivo a..i SOLO si existen en keypoint.csv
    objetivo_lista = []
    low = [x.lower() for x in main_labels]
    for ch in list("abcdefghi"):
        if ch in low:
            objetivo_lista.append(ch)

    # Si no hay nada, mostrar cartel y salir
    if not objetivo_lista:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "No hay letras a..i entrenadas en keypoint.csv.",
                   (20, 230), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv.putText(black, "Agrega etiquetas y entrena.", (20, 265),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Estado para UI
        try:
            abecedario_state = {
                "level": _level, "idx": 0, "total": 0, "current": "",
                "level_done": True, "show_refs": False,
                "waiting_ready": False, "left": None, "score": None,
            }
        except Exception:
            pass

        _, buf = cv.imencode('.jpg', black)
        try:
            for _ in range(180):
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        finally:
            return

    # map texto->idx
    name_to_idx = {s.lower(): i for i, s in enumerate(main_labels)}

    # ====== helpers de UI ======
    def draw_header(img, w):
        lvl_text = {1: "LVL Fácil", 2: "LVL Medio", 3: "LVL DIFICIL (examen)"}[_level]
        cv.putText(img, f"Abecedario — {lvl_text}", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        cv.line(img, (10, 36), (w-10, 36), (100,100,100), 1)

    def draw_progress(img, i_curr, total):
        cv.putText(img, f"Progreso: {i_curr}/{total}", (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 200), 2)

    def draw_target(img, ch):
        cv.putText(img, f"Letra objetivo: {ch.upper()}", (10, 95),
                   cv.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)

    # ====== CONFIG del nivel (y reset de estado) ======
    def configure_level():
        nonlocal _level, seq_names, show_refs, timed_mode, seq_idxs
        nonlocal i_curr, vote_buf, holding, hold_t0, done
        nonlocal score, per_letter_penalty, per_letter_t0
        nonlocal waiting_start_lv3, finished_and_saved

        if _level == 1:
            seq_names = list(objetivo_lista)
            show_refs = True
            timed_mode = False
        elif _level == 2:
            seq_names = list(objetivo_lista)
            random.shuffle(seq_names)
            show_refs = True
            timed_mode = False
        else:  # 3
            seq_names = list(objetivo_lista)
            random.shuffle(seq_names)
            show_refs = False
            timed_mode = True

        seq_idxs = [name_to_idx[ch] for ch in seq_names]

        # Reset de estado del juego
        i_curr = 0
        vote_buf = deque(maxlen=WIN_VOTES)
        holding = False
        hold_t0 = 0.0
        done = False

        score = 100.0
        per_letter_penalty = (100.0 / len(seq_names)) if len(seq_names) > 0 else 0.0

        per_letter_t0 = 0.0
        try:
            waiting_start_lv3 = timed_mode and (not bool(lv3_ready_flag))
        except Exception:
            waiting_start_lv3 = timed_mode

        finished_and_saved = False

        # Publicar estado inicial
        try:
            abecedario_state = {
                "level": _level,
                "idx": 0,
                "total": len(seq_names),
                "current": (seq_names[0] if seq_names else ""),
                "level_done": False,
                "show_refs": show_refs,
                "waiting_ready": waiting_start_lv3,
                "left": (LV3_PER_LETTER_SEC if waiting_start_lv3 else (LV3_PER_LETTER_SEC if timed_mode else None)),
                "score": (float(score) if timed_mode else None),
            }
        except Exception:
            pass

    # ====== construir primera configuración ======
    seq_names = []
    show_refs = True
    timed_mode = False
    seq_idxs = []
    i_curr = 0
    vote_buf = deque(maxlen=WIN_VOTES)
    holding = False
    hold_t0 = 0.0
    done = False
    score = 100.0
    per_letter_penalty = 0.0
    per_letter_t0 = 0.0
    waiting_start_lv3 = False
    finished_and_saved = False

    configure_level()

    # ====== Cámara ======
    cap = cv.VideoCapture(0)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            # --- detectar cambio de nivel en caliente ---
            try:
                new_level = int(abecedario_level)
            except Exception:
                new_level = _level
            if new_level != _level:
                _level = new_level
                configure_level()
                # Mensaje visual
                cv.putText(debug, f"Cambiado a nivel {_level}", (10, h-20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            draw_header(debug, w)
            draw_progress(debug, i_curr, len(seq_names))

            # === Nivel terminado ===
            if done:
                if _level in (1, 2):
                    msg = "Nivel completado. Pulsa 'Siguiente nivel' en la página."
                else:
                    msg = f"Examen terminado. Puntaje: {round(score,1)}"
                (tw, th), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                cv.putText(debug, msg, ((w - tw)//2, h//2),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                # AUTOGUARDADO (solo una vez) en LVL 3
                if _level == 3 and not finished_and_saved:
                    ok_save, err = _auto_guardar_lv3(score)
                    finished_and_saved = True
                    info = "Resultados guardados automáticamente ✓" if ok_save else f"No se pudo guardar: {err}"
                    cv.putText(debug, f"({info})", (10, h-20),
                               cv.FONT_HERSHEY_SIMPLEX, 0.6,
                               (0, 255, 0) if ok_save else (0, 0, 255), 2)

                # Estado final para UI
                try:
                    abecedario_state = {
                        "level": _level,
                        "idx": len(seq_names),
                        "total": len(seq_names),
                        "current": "",
                        "level_done": True,
                        "show_refs": show_refs,
                        "waiting_ready": False,
                        "left": 0.0 if _level == 3 else None,
                        "score": float(score) if _level == 3 else None,
                    }
                except Exception:
                    pass

                _, buf = cv.imencode('.jpg', debug)
                try:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                    break
                continue

            # L3: esperar “¿Listo?”
            if waiting_start_lv3:
                cv.putText(debug, "DIFÍCIL: Pulsa '¿Listo?' en la página para comenzar.",
                           (10, 135), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 2)

                # Estado para el HTML
                try:
                    abecedario_state = {
                        "level": _level,
                        "idx": i_curr,
                        "total": len(seq_names),
                        "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                        "level_done": False,
                        "show_refs": show_refs,
                        "waiting_ready": True,
                        "left": LV3_PER_LETTER_SEC,
                        "score": float(score),
                    }
                except Exception:
                    pass

                # Emitir frame
                _, buf = cv.imencode('.jpg', debug)
                try:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                    break

                # refresca bandera (sin cortar el stream)
                try:
                    waiting_start_lv3 = not bool(lv3_ready_flag)
                except Exception:
                    waiting_start_lv3 = True
                if not waiting_start_lv3:
                    per_letter_t0 = time.time()
                continue

            # Si terminamos todas las letras
            if i_curr >= len(seq_names):
                done = True
                continue

            # Objetivo actual
            objetivo_name = seq_names[i_curr]
            objetivo_idx  = seq_idxs[i_curr]
            draw_target(debug, objetivo_name)

            # Mediapipe + pred
            image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            image.flags.writeable = True

            curr_winner_id = -1
            curr_winner_votes = 0
            pred_txt_show = ""

            if results and results.multi_hand_landmarks:
                hl = largest_hand(results.multi_hand_landmarks, w, h)
                brect = calc_bounding_rect(debug, hl)
                lm = calc_landmark_list(debug, hl)
                feats = pre_process_landmark(lm)

                debug = draw_landmarks(debug, lm)

                class_id, letra = safe_predict_label(feats)
                if letra is not None:
                    pred_txt_show = (letra or '').strip().upper()
                    cv.putText(debug, pred_txt_show, (brect[0], brect[1] - 10),
                               cv.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
                    vote_buf.append(class_id)
                else:
                    cv.putText(debug, f"ID {class_id}", (brect[0], brect[1] - 10),
                               cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
                    vote_buf.append(class_id)

                if len(vote_buf) >= 3:
                    curr_winner_id, curr_winner_votes = Counter(vote_buf).most_common(1)[0]
                else:
                    curr_winner_id, curr_winner_votes = class_id, 1

            # Lógica de hold (y tiempo en L3)
            now = time.time()
            correct_now = (curr_winner_id == objetivo_idx and curr_winner_votes >= VOTOS_MIN)

            if correct_now:
                if not holding:
                    holding = True
                    hold_t0 = now
                held = now - hold_t0
            else:
                holding = False
                held = 0.0

            # Barra de hold
            if holding:
                frac = min(1.0, held / HOLD_SEC)
                cv.putText(debug, f"Sosteniendo correcto: {held:0.1f}s",
                           (10, 165), cv.FONT_HERSHEY_SIMPLEX, 0.85, (40, 220, 40), 2)
                cv.rectangle(debug, (10, 175), (10 + int(300*frac), 195),
                             (40, 220, 40), -1)
                cv.rectangle(debug, (10, 175), (310, 195), (100, 100, 100), 1)
            else:
                if pred_txt_show:
                    cv.putText(debug, f"No coincide: {pred_txt_show}",
                               (10, 165), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)

            # Tiempo restante (solo L3)
            left_val = None
            if timed_mode:
                elapsed = now - per_letter_t0
                left = max(0.0, LV3_PER_LETTER_SEC - elapsed)
                left_val = left
                cv.putText(debug, f"Tiempo: {left:0.1f}s", (10, 135),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 2)

                if holding and (now - hold_t0) >= HOLD_SEC:
                    # acierto
                    i_curr += 1
                    vote_buf.clear()
                    holding = False
                    hold_t0 = 0.0
                    per_letter_t0 = time.time()
                elif elapsed >= LV3_PER_LETTER_SEC:
                    # fallo
                    score = max(0.0, score - per_letter_penalty)
                    i_curr += 1
                    vote_buf.clear()
                    holding = False
                    hold_t0 = 0.0
                    per_letter_t0 = time.time()
            else:
                # Fácil/Medio: sin tiempo por letra; avanza al cumplir HOLD_SEC
                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1
                    vote_buf.clear()
                    holding = False
                    hold_t0 = 0.0

            # === Publicar estado para el HTML ===
            try:
                abecedario_state = {
                    "level": _level,
                    "idx": i_curr,
                    "total": len(seq_names),
                    "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                    "level_done": (i_curr >= len(seq_names)),
                    "show_refs": show_refs,                  # el HTML decide mostrar/ocultar
                    "waiting_ready": False,                  # ya no estamos esperando aquí
                    "left": (float(left_val) if timed_mode else None),
                    "score": (float(score) if timed_mode else None),
                }
            except Exception:
                pass

            # Emitir frame
            _, buf = cv.imencode('.jpg', debug)
            try:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                break

    finally:
        try:
            cap.release()
        except:
            pass





def gen_frames_examen():
    global classifier, hands, labels

    letras = ['a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z']
    idx = 0
    puntaje = 0
    esperando_siguiente = False
    tiempo_espera = 1
    ultimo_acierto = 0
    tiempo_felicitacion = 0
    examen_terminado = False
    registro_guardado = False
    tiempo_felicitacion = 0

    cap = cv.VideoCapture(0)

    while True:
        if not examen_terminado:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv.flip(frame, 1)
            debug_image = copy.deepcopy(frame)

            # ✅ Ya no se requiere esperar distancia, comienza de inmediato

            image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            image.flags.writeable = True

            objetivo = letras[idx] if idx < len(letras) else None

            if results.multi_hand_landmarks and objetivo:
                for hand_landmarks in results.multi_hand_landmarks:
                    brect = calc_bounding_rect(debug_image, hand_landmarks)
                    landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                    processed = pre_process_landmark(landmark_list)
                    pred = classifier(processed)
                    letra_detectada = labels[pred]

                    debug_image = draw_landmarks(debug_image, landmark_list)
                    cv.putText(debug_image, letra_detectada.upper(), (brect[0], brect[1] - 10),
                               cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

                    if letra_detectada == objetivo and not esperando_siguiente:
                        puntaje += 1
                        idx += 1
                        esperando_siguiente = True
                        ultimo_acierto = time.time()
                        if idx >= len(letras):
                            tiempo_felicitacion = time.time()
                            examen_terminado = True
                        break

            if esperando_siguiente and (time.time() - ultimo_acierto >= tiempo_espera):
                esperando_siguiente = False

            if objetivo and idx < len(letras):
                cv.putText(debug_image, f"Letra actual: {objetivo.upper()}", (10, 50),
                           cv.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)

            progreso = int((idx / len(letras)) * 100)
            cv.rectangle(debug_image, (10, 70), (10 + progreso * 5, 100), (0, 255, 255), -1)
            cv.putText(debug_image, f"Progreso: {idx}/{len(letras)}", (10, 120),
                       cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if examen_terminado:
            mensaje = "¡Tienes 100 pts!"
            font = cv.FONT_HERSHEY_SIMPLEX
            escala = 1
            grosor = 3
            color = (0, 255, 0)

            (texto_ancho, texto_alto), _ = cv.getTextSize(mensaje, font, escala, grosor)
            alto, ancho = debug_image.shape[:2]
            x = (ancho - texto_ancho) // 2
            y = alto // 2
            cv.putText(debug_image, mensaje, (x, y), font, escala, color, grosor, cv.LINE_AA)

        _, buffer = cv.imencode('.jpg', debug_image)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    cap.release()

@app.route('/estado_palabras_basicas')
@login_required
@role_required('estudiante')
def estado_palabras_basicas():
    now = time.time()
    st = dict(current_word_state)  # copia
    st['age'] = now - (st['updated_at'] or now)  # segundos desde último update
    return st

def gen_frames_salud():
    """
    Stream de reconocimiento para el GRUPO: SALUD
    - Carga etiquetas desde model/keypoint_classifier/salud_label.csv
    - Usa modelo específico 'keypoint_classifier_salud.tflite' si existe; fallback a 'classifier'
    - Evalúa AMBAS manos; cada mano aporta un voto por frame
    - Sin barras ni progreso: cuando hay votos estables -> muestra la PALABRA en grande
    - Secuencias por sílabas: p.ej. HINCH + ADO => HINCHADO
    - Dibuja ejes y cuadrantes (Q1..Q4) solo como referencia visual (no restringe)
    """
    import time, math
    import numpy as np
    from collections import deque, Counter
    global hands

    # ---------- Parámetros ----------
    STABLE_VOTES = 3           # votos en ventana para considerar "estable"
    VOTE_WINDOW  = 9           # tamaño de la ventana deslizante (frames)
    SHOW_FINAL   = 2.2         # segundos a mostrar la palabra confirmada
    EDGE_EPS     = 0.04        # tolerancia en ejes para determinar cuadrante
    GAP_WINDOW   = 3.0         # máx. segundos entre sílabas de una misma palabra

    # ---------- Carga de labels (grupo SALUD) ----------
    salu_labels = load_labels_for('salud')  # lee model/keypoint_classifier/salud_label.csv
    if not salu_labels:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "Sin labels en salud_label.csv", (40, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    id2name = {i: (n or '').strip() for i, n in enumerate(salu_labels)}
    name2id = { (n or '').strip().lower(): i for i, n in enumerate(salu_labels)}

    # ---------- Clasificador del grupo (fallback al global) ----------
    try:
        salud_cls = KeyPointClassifier(
            model_path='model/keypoint_classifier/keypoint_classifier_salud.tflite'
        )
    except TypeError:
        salud_cls = classifier
    except Exception:
        salud_cls = classifier

    # ---------- Secuencias por sílabas ----------
    # Puedes agregar más mapeos aquí (todo lowercase):
    # "palabra_final": ["silaba1", "silaba2", ...]
    sequences = {
        "hinchado": ["hinch", "ado"],
        # ejemplo de otra palabra: "inflamado": ["infla", "mado"]
    }

    # Estado por secuencia (FSM simple)
    seq_state = {}
    for final_word, parts in sequences.items():
        seq_state[final_word] = {
            "idx": 0,        # índice de la sílaba esperada (0..len(parts)-1)
            "t_last": 0.0    # tiempo del último lock de sílaba
        }

    # ---------- (Opcional) reglas de gate por etiqueta ----------
    # Por pedido: reconocer en TODOS los cuadrantes → "any" para todas.
    gates_by_label = {}  # si quisieras restringir alguna: {"etiqueta": ("quadrant", 1)}

    def norm_offsets(x, y, w, h):
        """dx,dy normalizados al centro; dy positivo hacia ARRIBA."""
        cx, cy = w / 2.0, h / 2.0
        dx = (x - cx) / float(w)
        dy = -(y - cy) / float(h)
        return dx, dy

    def quadrant_from_tip(dx, dy, eps=EDGE_EPS):
        if abs(dx) < eps or abs(dy) < eps: return 0
        if dx >  eps and dy >  eps: return 1
        if dx < -eps and dy >  eps: return 2
        if dx < -eps and dy < -eps: return 3
        if dx >  eps and dy < -eps: return 4
        return 0

    def gate_ok(label_lower, dx, dy):
        mode, val = gates_by_label.get(label_lower, ("any", None))
        if mode == "any":
            return True
        if mode == "quadrant":
            return quadrant_from_tip(dx, dy, EDGE_EPS) == int(val)
        if mode == "bbox":
            xmin, xmax, ymin, ymax = val
            return (xmin <= dx <= xmax) and (ymin <= dy <= ymax)
        return True

    def draw_axes_and_quadrants(img):
        """Ejes + marcas de cuadrantes (solo visual)."""
        h, w = img.shape[:2]
        cx, cy = w//2, h//2
        # ejes
        cv.line(img, (cx, 0), (cx, h), (70,70,70), 1)
        cv.line(img, (0, cy), (w, cy), (70,70,70), 1)
        # etiquetas Q1..Q4
        cv.putText(img, "Q2", (10, 22), cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2, cv.LINE_AA)         # arriba-izq
        cv.putText(img, "Q1", (w-60, 22), cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2, cv.LINE_AA)        # arriba-der
        cv.putText(img, "Q3", (10, h-10), cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2, cv.LINE_AA)        # abajo-izq
        cv.putText(img, "Q4", (w-60, h-10), cv.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 2, cv.LINE_AA)      # abajo-der

    # ---------- Cámara ----------
    cap = cv.VideoCapture(0)
    cap.set(cv.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv.CAP_PROP_FPS, 30)

    # ---------- Estado de votación / visual ----------
    vote_buf = deque(maxlen=VOTE_WINDOW)  # guarda nombres (strings) que pasaron gate
    show_word  = ""
    show_until = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            # overlay de cuadrantes
            draw_axes_and_quadrants(debug)

            # --- MediaPipe manos ---
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB); rgb.flags.writeable = False
            results = hands.process(rgb); rgb.flags.writeable = True

            now = time.time()
            row = 0

            # ----- Evaluar AMBAS manos y votar por NOMBRE (si pasa gate) -----
            if results and results.multi_hand_landmarks:
                try:
                    pairs = list(zip(results.multi_hand_landmarks, results.multi_handedness))
                except Exception:
                    pairs = [(hl, None) for hl in results.multi_hand_landmarks]

                for hl, handed in pairs:
                    lm = calc_landmark_list(debug, hl)
                    debug = draw_landmarks(debug, lm)

                    # predicción -> nombre
                    feats = pre_process_landmark(lm)
                    try:
                        pid = int(salud_cls(feats))
                    except Exception:
                        pid = -1
                    name = id2name.get(pid, '').strip()
                    name_l = name.lower()

                    # punta del índice y cuadrante (solo display)
                    try:
                        x8, y8 = lm[8]
                    except Exception:
                        x8, y8 = w // 2, h // 2
                    dx, dy = norm_offsets(x8, y8, w, h)
                    quad   = quadrant_from_tip(dx, dy, EDGE_EPS)

                    # gate (por defecto: todos pasan)
                    ok_gate = bool(name) and gate_ok(name_l, dx, dy)

                    # punto (verde si pasa)
                    cv.circle(debug, (x8, y8), 6, (0, 255, 0) if ok_gate else (140, 140, 140), -1)

                    # leyenda por mano
                    try:
                        side = handed.classification[0].label  # 'Left'/'Right'
                    except Exception:
                        side = ""
                    if name:
                        tag = f"{side}: {name.upper()} (Q{quad})" if side else f"{name.upper()} (Q{quad})"
                        cv.putText(debug, tag, (10, 30 + 24*row),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.65, (220,255,220), 2, cv.LINE_AA)
                        row += 1

                    # votar si pasa gate
                    if ok_gate:
                        vote_buf.append(name_l)

            # ----- Conteo de votos actuales -----
            stable_now = set()
            if vote_buf:
                counts = Counter(vote_buf)
                # etiquetas que ya superaron el umbral
                stable_now = {lbl for lbl, c in counts.items() if c >= STABLE_VOTES}

            # ----- Lógica de SECUENCIAS (p.ej., HINCH + ADO => HINCHADO) -----
            fired_sequence = None
            for final_word, parts in sequences.items():
                st = seq_state[final_word]

                # si existe la palabra completa como clase y aparece estable, dispara directo
                if final_word in stable_now:
                    fired_sequence = final_word
                    # reset del estado para futuras detecciones
                    st["idx"] = 0
                    st["t_last"] = 0.0
                    break

                # si no existe completa o aún no apareció, evaluamos por sílabas
                # idx indica qué sílaba esperamos ahora
                idx = st["idx"]
                # si pasó mucho tiempo desde la última sílaba, reinicia
                if idx > 0 and (now - st["t_last"]) > GAP_WINDOW:
                    st["idx"] = 0
                    idx = 0

                # ¿la sílaba esperada está estable?
                if idx < len(parts) and parts[idx] in stable_now:
                    # avanzamos a la siguiente
                    st["idx"] += 1
                    st["t_last"] = now
                    # ¿completamos todas las sílabas?
                    if st["idx"] >= len(parts):
                        fired_sequence = final_word
                        # reset para siguientes ejecuciones
                        st["idx"] = 0
                        st["t_last"] = 0.0
                        break

            # si alguna secuencia disparó, mostramos la palabra final
            if fired_sequence:
                show_word  = fired_sequence.upper()
                show_until = now + SHOW_FINAL
                vote_buf.clear()

            # ----- Overlay principal (sin barras) -----
            cv.putText(debug, "Reconocimiento: SALUD (palabras entrenadas)", (10, h - 18),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv.LINE_AA)

            # Animación de palabra confirmada
            if show_word and now <= show_until:
                frac = max(0.0, 1.0 - (show_until - now) / SHOW_FINAL)
                scale = 1.45
                (tw, th), _ = cv.getTextSize(show_word, cv.FONT_HERSHEY_SIMPLEX, scale, 4)
                margin = 20
                x0 = margin
                x1 = max(margin, w - tw - margin)
                x  = int(x0 + (x1 - x0) * frac)
                y  = int(h * 0.82) + int(10 * math.sin(frac * math.pi))
                cv.putText(debug, show_word, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, (50, 255, 50), 4, cv.LINE_AA)
            elif now > show_until:
                show_word = ""

            # ----- Emitir frame -----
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

def gen_frames_saludos():
    """
    Detecta palabras entrenadas (grupo 'saludos') y muestra SOLO la palabra final:
      - 'hola'     → cuadrante 1 (arriba-derecha)
      - 'gracias'  → franja rectangular central inferior
      - 'si'       → **secuencial**: primero 's' y luego 'i' (sin restricción espacial por defecto)
    También acepta sílabas ('ho','la','gra','cias') si existen.
    No dibuja barras ni contadores; solo la palabra final.
    """
    import time, math
    import numpy as np
    from collections import deque, Counter
    global hands

    # ---------- PARÁMETROS DE GATE ----------
    EDGE_EPS       = 0.04
    GATE_X_HALF    = 0.18
    GATE_Y_TOP     = -0.06
    GATE_Y_BOTTOM  = -0.55

    # ---------- Labels del grupo 'saludos' ----------
    sal_labels = load_labels_for('saludos')
    if not sal_labels:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "sin labels en saludos_label.csv", (40, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    # Normalizador simple (minúsculas y sin tildes)
    def _norm(s: str) -> str:
        s = (s or '').strip().lower()
        return (s.replace('á','a').replace('é','e').replace('í','i')
                 .replace('ó','o').replace('ú','u'))

    id2name = {i: (n or '').strip() for i, n in enumerate(sal_labels)}
    name2id = {_norm(n): i for i, n in enumerate(sal_labels)}

    # ---------- GATES por etiqueta ----------
    def gate_for(label_norm):
        if label_norm in ("hola","ho","la"):
            return ("quadrant", 1)  # Q1
        if label_norm in ("gracias","gra","cias"):
            return ("bbox", (-GATE_X_HALF, GATE_X_HALF, GATE_Y_BOTTOM, GATE_Y_TOP))
        # S e I sin restricción (cámbialo si quieres)
        if label_norm in ("s","i"):
            return ("any", None)
        return ("any", None)

    # Clasificador del grupo 'saludos' si existe
    try:
        sal_cls = KeyPointClassifier(model_path='model/keypoint_classifier/keypoint_classifier_saludos.tflite')
    except Exception:
        sal_cls = classifier

    # ---------- Cámara ----------
    cap = cv.VideoCapture(0)
    cap.set(cv.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv.CAP_PROP_FPS, 30)

    # Votación (por nombres que pasan gate) + animación final
    vote_buf = deque(maxlen=7)
    STABLE_VOTES  = 3
    SHOW_FINAL    = 2.0
    show_word     = ""
    show_until    = 0.0
    refractory_until = 0.0  # evita repetir inmediatamente

    # FSM para HOLA y GRACIAS (cuando se usan sílabas)
    GAP_WINDOW = 3.0

    ho_locked = la_locked = False
    t_ho = t_la = 0.0

    gra_locked = cias_locked = False
    t_gra = t_cias = 0.0

    # ---------- NUEVO: FSM para SI = S → I ----------
    s_locked = False
    i_locked = False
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

    def region_gracias(dx, dy):
        return (abs(dx) <= GATE_X_HALF) and (GATE_Y_BOTTOM <= dy <= GATE_Y_TOP)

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
            if not ok: break

            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            draw_axes(debug)
            draw_gracias_zone(debug)

            # MediaPipe
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB); rgb.flags.writeable = False
            results = hands.process(rgb); rgb.flags.writeable = True

            now = time.time()

            # ----- evaluar ambas manos y votar por NOMBRE si pasa su gate -----
            if results and results.multi_hand_landmarks:
                try:
                    pairs = list(zip(results.multi_hand_landmarks, results.multi_handedness))
                except Exception:
                    pairs = [(hl, None) for hl in results.multi_hand_landmarks]

                for hl, _handed in pairs:
                    lm = calc_landmark_list(debug, hl)
                    debug = draw_landmarks(debug, lm)

                    # pred → nombre normalizado
                    feats = pre_process_landmark(lm)
                    try:
                        pid = int(sal_cls(feats))
                    except Exception:
                        pid = -1
                    raw_name = id2name.get(pid, '')
                    name_norm = _norm(raw_name)

                    x8, y8 = lm[8]
                    dx, dy = norm_offsets(x8, y8, w, h)

                    # gate
                    gtype, gval = gate_for(name_norm)
                    ok_gate = False
                    if gtype == "any":
                        ok_gate = True
                    elif gtype == "quadrant":
                        ok_gate = (quadrant_from_tip(dx, dy, EDGE_EPS) == int(gval))
                    elif gtype == "bbox":
                        xmin, xmax, ymin, ymax = gval
                        ok_gate = (xmin <= dx <= xmax) and (ymin <= dy <= ymax)

                    # punto índice
                    cv.circle(debug, (x8, y8), 6, (0,255,0) if ok_gate else (140,140,140), -1)

                    if name_norm and ok_gate:
                        vote_buf.append(name_norm)

            # ---------- lógica de palabras completas (sin barras) ----------
            counts = Counter(vote_buf)

            # HOLA: usar palabra si existe; si no, ho+la por votos
            hola_ok = ("hola" in name2id and counts.get("hola", 0) >= STABLE_VOTES) or \
                      (counts.get("ho", 0) >= STABLE_VOTES and counts.get("la", 0) >= STABLE_VOTES)

            # GRACIAS: análogo
            gracias_ok = ("gracias" in name2id and counts.get("gracias", 0) >= STABLE_VOTES) or \
                         (counts.get("gra", 0) >= STABLE_VOTES and counts.get("cias", 0) >= STABLE_VOTES)

            # ===== NUEVO: SI como secuencia S → I (sin restricción espacial) =====
            # Votos por letras
            cnt_s = counts.get("s", 0)
            cnt_i = counts.get("i", 0)

            # Desbloqueo por votos + ventana de tiempo
            if not s_locked and cnt_s >= STABLE_VOTES:
                s_locked = True
                t_s = now
                vote_buf.clear()  # limpia para que la 'i' siguiente cuente fresca

            elif s_locked and not i_locked:
                # si pasa demasiado tiempo sin 'i', resetea
                if (now - t_s) > GAP_WINDOW:
                    s_locked = False
                elif cnt_i >= STABLE_VOTES:
                    i_locked = True
                    t_i = now

            si_ok = s_locked and i_locked

            # Cuando una palabra está lista, muestra SOLO la palabra y entra en periodo refractario
            if now >= refractory_until:
                if hola_ok:
                    show_word = "HOLA"; show_until = now + SHOW_FINAL
                    refractory_until = show_until
                    vote_buf.clear()
                    # reset SI por si venías en mitad
                    s_locked = i_locked = False
                elif gracias_ok:
                    show_word = "GRACIAS"; show_until = now + SHOW_FINAL
                    refractory_until = show_until
                    vote_buf.clear()
                    s_locked = i_locked = False
                elif si_ok:
                    show_word = "SI"; show_until = now + SHOW_FINAL
                    refractory_until = show_until
                    vote_buf.clear()
                    # reset la FSM de SI para futuras detecciones
                    s_locked = i_locked = False

            # Render: SOLO palabra final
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

            # Reset parcial de FSM SI si se venció la ventana sin completar
            if s_locked and not i_locked and (now - t_s) > GAP_WINDOW:
                s_locked = i_locked = False

            # Emitir frame
            try:
                _, buffer = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                break

            time.sleep(0.002)

    finally:
        try: cap.release()
        except: pass

def gen_frames_palabras_basicas():
    """
    Secuencia de letras/palabras para práctica básica.
    - Ya NO usa WORDS_START_IDX.
    - Toma como objetivos las letras de 'letras_abecedario' (en su orden).
      Si alguna no existe en labels, la omite y avisa.
    - Si no hay 'letras_abecedario' o queda vacío, usa TODAS las labels.
    - Usa safe_predict_label() para evitar IndexError si el modelo devuelve id fuera de rango.
    """
    global classifier, hands, reiniciar_palabras_flag
    try:
        global current_word_state
    except NameError:
        current_word_state = {'objetivo':'','pred':'','match':False,'updated_at':0.0}

    cap = cv.VideoCapture(0)

    # Construye objetivos dinámicamente
    names, idxs, missing = build_basic_targets_from_letras_or_all()
    if not names:
        # no debería pasar, pero por si acaso
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "Sin objetivos disponibles (labels vacías).", (40, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        _, buf = cv.imencode('.jpg', black)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        cap.release()
        return

    palabra_idx_local = 0
    esperando_siguiente = False
    tiempo_espera = 1.0
    ultimo_acierto = 0.0
    mostrar_felicitacion = False
    esperando_inicio = True
    last_match_ts = time.time()

    # para mostrar el aviso de faltantes solo un rato
    show_missing_until = time.time() + 4.0 if missing else 0.0

    def draw_status(image, text, color, y0=150):
        cv.putText(image, text, (10, y0), cv.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv.LINE_AA)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv.flip(frame, 1)
            debug_image = copy.deepcopy(frame)

            if esperando_inicio:
                esperando_inicio = False

            if reiniciar_palabras_flag:
                palabra_idx_local = 0
                reiniciar_palabras_flag = False
                mostrar_felicitacion = False
                esperando_inicio = True
                last_match_ts = time.time()
                # reconstruye por si agregaste letras nuevas mientras tanto
                names, idxs, missing = build_basic_targets_from_letras_or_all()
                show_missing_until = time.time() + 4.0 if missing else 0.0

            if not mostrar_felicitacion:
                image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = hands.process(image)
                image.flags.writeable = True

                objetivo_name = names[palabra_idx_local] if palabra_idx_local < len(names) else None
                objetivo_idx  = idxs[palabra_idx_local]  if palabra_idx_local < len(idxs)  else None

                pred_txt = ''
                class_id = -1

                if results.multi_hand_landmarks and objetivo_name is not None:
                    for hand_landmarks in results.multi_hand_landmarks:
                        brect = calc_bounding_rect(debug_image, hand_landmarks)
                        landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                        processed = pre_process_landmark(landmark_list)

                        # Predicción segura
                        class_id, letra = safe_predict_label(processed)

                        # Dibuja landmarks siempre
                        debug_image = draw_landmarks(debug_image, landmark_list)

                        # Muestra predicción si hay etiqueta
                        if letra is not None:
                            pred_txt = letra
                            cv.putText(debug_image, letra.upper(), (brect[0], brect[1] - 10),
                                       cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                        else:
                            pred_txt = f"ID {class_id}"
                            cv.putText(debug_image, pred_txt, (brect[0], brect[1] - 10),
                                       cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)

                        # Acierto exacto y 'debounce'
                        if (class_id == objetivo_idx) and not esperando_siguiente:
                            palabra_idx_local += 1
                            esperando_siguiente = True
                            ultimo_acierto = time.time()
                            last_match_ts = ultimo_acierto
                            if palabra_idx_local >= len(names):
                                mostrar_felicitacion = True
                            break

                # Debounce entre aciertos
                if esperando_siguiente and (time.time() - ultimo_acierto >= tiempo_espera):
                    esperando_siguiente = False

                # UI: objetivo y progreso
                if objetivo_name and palabra_idx_local < len(names):
                    cv.putText(debug_image, f"Objetivo: {objetivo_name.upper()}",
                               (10, 50), cv.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)
                    progreso = int((palabra_idx_local / len(names)) * 100)
                    cv.rectangle(debug_image, (10, 80), (10 + int(progreso * 5), 100),
                                 (0, 255, 255), -1)
                    cv.putText(debug_image, f"Progreso: {palabra_idx_local}/{len(names)}",
                               (10, 120), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                # Avisos
                now = time.time()
                if mostrar_felicitacion:
                    pass
                else:
                    if pred_txt:
                        if class_id == objetivo_idx:
                            draw_status(debug_image, "✅ Correcto", (40, 200, 40), y0=150)
                        else:
                            # Si hubo pred distinta, lo mostramos
                            draw_status(debug_image, f"❌ No coincide: {str(pred_txt).upper()}",
                                        (0, 0, 255), y0=150)
                            sin_acierto = int(now - last_match_ts)
                            if sin_acierto >= 8:
                                draw_status(debug_image, "Tip: acerca la mano, separa dedos y mantén estable.",
                                            (0, 215, 255), y0=185)
                            elif sin_acierto >= 4:
                                draw_status(debug_image, "Tip: reencuadra la mano y repite la postura objetivo.",
                                            (0, 215, 255), y0=185)
                    else:
                        draw_status(debug_image, "⏳ Esperando detección…", (0, 215, 255), y0=150)

                # Mensaje de letras faltantes (solo unos segundos)
                if missing and now < show_missing_until:
                    msg = "Faltan entrenar: " + ", ".join(missing)
                    cv.putText(debug_image, msg, (10, 140 if not pred_txt else 215),
                               cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 215, 255), 2, cv.LINE_AA)

                # (Opcional) estado para el front
                current_word_state['objetivo'] = objetivo_name or ''
                current_word_state['pred'] = (pred_txt or '')
                current_word_state['match'] = (class_id == objetivo_idx) if (objetivo_name is not None and class_id >= 0) else False
                current_word_state['updated_at'] = now

            else:
                mensaje = "¡Felicidades! ¿Deseas repetirlo?"
                font = cv.FONT_HERSHEY_SIMPLEX
                (tw, th), _ = cv.getTextSize(mensaje, font, 1, 3)
                h, w = debug_image.shape[:2]
                x = (w - tw)//2; y = h//2
                cv.putText(debug_image, mensaje, (x, y), font, 1, (0, 255, 0), 3, cv.LINE_AA)

            # Emitir frame
            _, buffer = cv.imencode('.jpg', debug_image)
            try:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                break

            # Mantener la felicitación visible un rato (sin cortar)
            if mostrar_felicitacion and (time.time() - ultimo_acierto > 10):
                _, buffer = cv.imencode('.jpg', debug_image)
                try:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                    break
                continue
    finally:
        try:
            cap.release()
        except:
            pass



from collections import deque, Counter

# Pon esto una sola vez cerca de tus imports:

def gen_frames_palabras_movimiento():
    """
    Secuencia de palabras dinámicas usando PointHistoryClassifier (TFLite).
    Endurecido para evitar 'freeze' por excepciones, doble stream, o lecturas fallidas.
    """
    global hands, phc, ph_labels

    # Evita dos streams a la vez
    if not stream_lock.acquire(blocking=False):
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "Cámara en uso por otro módulo…", (40, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        _, buf = cv.imencode('.jpg', black)
        # Envía un ratito el mensaje y termina
        for _ in range(120):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    cap = cv.VideoCapture(0)  # << NO cambio tu forma de abrirla
    try:
        # --- config básica (opcional, no cambia backend) ---
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv.CAP_PROP_FPS, 30)

        history_length = 16  # mismo que tu modelo
        point_history = deque(maxlen=history_length)

        # Labels dinámicas (robusto: omite 0 solo si es 'neutral')
        STOP_WORDS = {'stop','none','invalid','background','neutral','no movimiento','no_movimiento','idle'}
        load_ph_labels()
        names, idxs = [], []
        for i, n in enumerate(ph_labels or []):
            if not n: continue
            if i == 0 and n.strip().lower() in STOP_WORDS:
                continue
            names.append(n)
            idxs.append(i)

        if not names:
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            cv.putText(black, "Sin labels dinámicas válidas. Ve a Entrenar → Movimiento.", (20, 240),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            _, buf = cv.imencode('.jpg', black)
            for _ in range(180):
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            return

        objetivo_idx_local = 0
        esperando_siguiente = False
        tiempo_espera = 1.0
        ultimo_acierto = 0.0
        mostrar_felicitacion = False
        last_match_ts = time.time()

        vote_buf = deque(maxlen=7)

        def draw_status(image, text, color, y0=150):
            cv.putText(image, text, (10, y0), cv.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv.LINE_AA)

        failed_reads = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                # No cortes el stream por un frame fallido
                failed_reads += 1
                if failed_reads > 50:
                    # demasiados fallos seguidos → salimos
                    break
                time.sleep(0.02)
                continue
            failed_reads = 0

            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            # MediaPipe
            try:
                rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                rgb.flags.writeable = True
            except Exception as e:
                print("[palabras_mov] MP error:", e)
                time.sleep(0.01)
                continue

            # Punta del índice o (0,0)
            if results.multi_hand_landmarks:
                hl = results.multi_hand_landmarks[0]
                landmark_list = calc_landmark_list(debug, hl)
                debug = draw_landmarks(debug, landmark_list)
                ix, iy = landmark_list[8]
                point_history.append([ix, iy])
            else:
                point_history.append([0, 0])

            # Clasificación cuando hay ventana completa
            pred_txt = ''
            pred_id = -1
            hay_pred = False
            if len(point_history) == history_length:
                feats = pre_process_point_history(debug, point_history)  # [x1,y1,...]
                try:
                    pred_id = phc(feats)  # int
                except Exception as e:
                    print("[palabras_mov] TFLite error:", e)
                    pred_id = -1
                if 0 <= pred_id < len(ph_labels):
                    pred_txt = ph_labels[pred_id]
                    # válido si pertenece a 'names/idxs'
                    hay_pred = (pred_id in idxs)

            if hay_pred:
                vote_buf.append(pred_id)
                winner, cnt = Counter(vote_buf).most_common(1)[0]
            else:
                winner, cnt = -1, 0

            # Objetivo actual
            objetivo_name = names[objetivo_idx_local] if objetivo_idx_local < len(names) else None
            objetivo_id   = idxs[objetivo_idx_local]  if objetivo_idx_local  < len(idxs)  else None

            # UI: texto y barra
            if objetivo_name and objetivo_idx_local < len(names):
                cv.putText(debug, f"Gesto actual: {objetivo_name.upper()}", (10, 40),
                           cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
                progreso = int((objetivo_idx_local / len(names)) * 100)
                cv.rectangle(debug, (10, 60), (10 + int(progreso * 5), 80), (0, 255, 255), -1)
                cv.putText(debug, f"Progreso: {objetivo_idx_local}/{len(names)}",
                           (10, 105), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            debug = draw_point_history(debug, point_history)

            now = time.time()
            if not mostrar_felicitacion and objetivo_name is not None:
                if hay_pred:
                    cv.putText(debug, f"Pred: {pred_txt.upper()}",
                               (10, 135), cv.FONT_HERSHEY_SIMPLEX, 0.9, (200, 255, 200), 2)
                    if (winner == objetivo_id) and not esperando_siguiente:
                        objetivo_idx_local += 1
                        esperando_siguiente = True
                        ultimo_acierto = now
                        last_match_ts = ultimo_acierto
                        if objetivo_idx_local >= len(names):
                            mostrar_felicitacion = True
                    else:
                        if winner in idxs and winner != objetivo_id:
                            shown = ph_labels[winner] if 0 <= winner < len(ph_labels) else f"id {winner}"
                            draw_status(debug, f"❌ No coincide: {str(shown).upper()}",
                                        (0, 0, 255), y0=165)
                            sin_acierto = int(now - last_match_ts)
                            if sin_acierto >= 8:
                                draw_status(debug, "Tip: gesto más claro/constante.", (0, 215, 255), y0=195)
                            elif sin_acierto >= 4:
                                draw_status(debug, "Tip: encuadre estable y ritmo constante.", (0, 215, 255), y0=195)
                        else:
                            draw_status(debug, "⏳ Reuniendo trayectoria…", (0, 215, 255), y0=165)
                else:
                    draw_status(debug, "⏳ Esperando ventana completa de movimiento…",
                                (0, 215, 255), y0=165)

                # Debounce
                if esperando_siguiente and (now - ultimo_acierto >= tiempo_espera):
                    esperando_siguiente = False

            if mostrar_felicitacion:
                msg = "¡Felicidades! ¿Deseas repetir?"
                (tw, th), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 1, 3)
                x = (w - tw)//2; y = h//2
                cv.putText(debug, msg, (x, y), cv.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3, cv.LINE_AA)

            # Emitir frame (maneja desconexión del cliente)
            try:
                _, buffer = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                break

            # Pequeña cesión de CPU evita watchdogs y bloqueos
            time.sleep(0.002)

            # Mantener felicitación un rato sin cortar
            if mostrar_felicitacion and (time.time() - ultimo_acierto > 10):
                try:
                    _, buffer = cv.imencode('.jpg', debug)
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                    break
                continue

    except Exception as e:
        print("[gen_frames_palabras_movimiento] Excepción:", e)
    finally:
        try: cap.release()
        except: pass
        stream_lock.release()


if __name__ == '__main__':
    # Solo lanza Flask, no la cámara
    app.run(debug=True, threaded=True, use_reloader=False)