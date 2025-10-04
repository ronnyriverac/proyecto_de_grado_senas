# abc3.py
from flask import Blueprint, render_template, Response, jsonify, session, request, redirect, url_for
import time, random, csv as _csv
from collections import deque, Counter
import cv2 as cv
import numpy as np
import mediapipe as mp

from basededatos import get_connection
from model import KeyPointClassifier
from cv_utils import (
    ensure_file, calc_bounding_rect, calc_landmark_list,
    pre_process_landmark, draw_landmarks, largest_hand
)

# ---------- Blueprint ----------
abc3_bp = Blueprint("abc3", __name__)

# ---------- Rutas/archivos ABC3 ----------
ABC3_LABELS_PATH = 'model/keypoint_classifier/ABC3_model/ABC3_label.csv'
ABC3_CSV_PATH    = 'model/keypoint_classifier/ABC3_model/ABC3.csv'
ABC3_TFLITE_PATH = 'model/keypoint_classifier/ABC3_model/ABC3.tflite'

# ---------- Estado ABC3 ----------
abc3_level = 1                 # 1=Fácil, 2=Medio, 3=Difícil
lv3_ready_flag_abc3 = False    # “¿Listo?” para L3 (examen)
abc3_state = {
    "level": 1, "idx": 0, "total": 0, "current": "",
    "level_done": False, "show_refs": True,
    "waiting_ready": False, "left": None, "score": None
}

# ---------- Seguridad local (evita import circular con app) ----------
from functools import wraps
def login_required_abc3(f):
    @wraps(f)
    def wrap(*args, **kwargs):
        if 'usuario' in session:
            return f(*args, **kwargs)
        return redirect(url_for('login'))
    return wrap

def role_required_abc3(*roles):
    roles = [r.lower() for r in roles]
    def deco(f):
        @wraps(f)
        def wrap(*args, **kwargs):
            u = session.get('usuario')
            if not u:
                return redirect(url_for('login'))
            rol = (u.get('rol') or '').strip().lower() if isinstance(u, dict) else None
            if rol not in roles:
                return "No autorizado para esta sección.", 403
            return f(*args, **kwargs)
        return wrap
    return deco

# ---------- Modelo + MediaPipe (local al módulo) ----------
try:
    classifier_abc3
except NameError:
    classifier_abc3 = KeyPointClassifier(model_path=ABC3_TFLITE_PATH)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ---------- Labels ABC3 ----------
def load_labels_abc3():
    ensure_file(ABC3_LABELS_PATH)
    out = []
    with open(ABC3_LABELS_PATH, encoding='utf-8-sig', newline='') as f:
        r = _csv.reader(f)
        for row in r:
            if not row: 
                continue
            name = (row[0] if isinstance(row, list) else str(row)).strip()
            if name:
                out.append(name)
    return out

# ---------- Stream principal ABC3 ----------
def gen_frames_abc3():
    """
    Módulo ABC3 (entrenamiento guiado/examen):
      - Solo usa clases que tengan muestras en ABC3.csv y label válido.
      - Niveles: 1 (orden), 2 (shuffle), 3 (examen cronometrado).
      - HOLD 1s con ventana de votos para validar cada objetivo.
      - En L3 guarda puntaje en registros_abecedario1 (nombre, apellido, puntaje).
    """
    HOLD_SEC = 1.0
    WIN_VOTES = 7
    VOTOS_MIN = 4
    L3_PER_LETTER_SEC = 5.0

    # Labels y normalización
    labels_abc3 = load_labels_abc3()
    labels_norm = [(s or '').strip() for s in labels_abc3 if (s or '').strip()]

    # Índices con muestras en ABC3.csv
    def trained_label_indices(csv_path):
        ensure_file(csv_path)
        seen = set()
        try:
            with open(csv_path, newline='') as f:
                rr = _csv.reader(f)
                for row in rr:
                    if not row: 
                        continue
                    try:
                        seen.add(int(row[0]))
                    except:
                        pass
        except Exception:
            pass
        return seen

    trained_idxs = trained_label_indices(ABC3_CSV_PATH)
    valid_idxs = sorted(i for i in trained_idxs if 0 <= i < len(labels_norm))

    if not valid_idxs:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "ABC3: No hay clases válidas (CSV/labels).", (20, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    # Mapas/objetivos
    name_to_idx_valid = {labels_norm[i].lower(): i for i in valid_idxs}
    objetivos = [labels_norm[i].lower() for i in valid_idxs]

    # Predicción segura con ABC3
    def safe_predict_label_for(processed):
        try:
            cid = int(classifier_abc3(processed))
        except Exception:
            return -1, None
        if 0 <= cid < len(labels_norm):
            return cid, labels_norm[cid]
        return cid, None

    # UI helpers
    def header(img, w, lvl):
        txt = {1:"LVL Fácil",2:"LVL Medio",3:"LVL DÍFICIL (examen)"}[lvl]
        cv.putText(img, f"ABC3 — {txt}", (10,30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        cv.line(img, (10,36), (w-10,36), (100,100,100), 1)

    def progress(img, i, total):
        cv.putText(img, f"Progreso: {i}/{total}", (10,60), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,200), 2)

    def target(img, name):
        cv.putText(img, f"Objetivo: {name.upper()}", (10,95), cv.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 2)

    # Autoguardado L3
    def _auto_guardar_lv3(score_value: float):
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
                    "INSERT INTO registros_abecedario1 (nombre, apellido, puntaje) VALUES (%s,%s,%s)",
                    (nombre, apellido, puntaje_int)
                )
                conn.commit()
            return True, None
        except Exception as e:
            return False, str(e)

    # Nivel actual
    try:
        _level = int(abc3_level)
    except Exception:
        _level = 1

    # Config por nivel
    def configure_level():
        nonlocal seq_names, seq_idxs, show_refs, timed_mode
        nonlocal i_curr, vote_buf, holding, hold_t0, done
        nonlocal score, penalty, per_letter_t0, waiting_start_l3, finished_and_saved

        seq_names = list(objetivos)
        if _level in (2, 3):
            random.shuffle(seq_names)

        show_refs = (_level in (1, 2))
        timed_mode = (_level == 3)

        seq_idxs = [name_to_idx_valid.get(n, -1) for n in seq_names]

        i_curr = 0
        vote_buf = deque(maxlen=WIN_VOTES)
        holding = False
        hold_t0 = 0.0
        done = False

        score = 100.0
        penalty = (100.0 / max(1, len(seq_names)))
        per_letter_t0 = 0.0
        waiting_start_l3 = timed_mode and (not bool(lv3_ready_flag_abc3))
        finished_and_saved = False

        abc3_state.update({
            "level": _level, "idx": 0, "total": len(seq_names),
            "current": (seq_names[0] if seq_names else ""), "level_done": False,
            "show_refs": show_refs, "waiting_ready": waiting_start_l3,
            "left": (L3_PER_LETTER_SEC if timed_mode else None),
            "score": (float(score) if timed_mode else None),
        })

    # Vars runtime
    seq_names=[]; seq_idxs=[]
    show_refs=True; timed_mode=False
    i_curr=0; vote_buf=deque(maxlen=WIN_VOTES)
    holding=False; hold_t0=0.0; done=False
    score=100.0; penalty=0.0; per_letter_t0=0.0
    waiting_start_l3=False; finished_and_saved=False

    configure_level()

    # Cámara
    cap = cv.VideoCapture(0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            # Cambio de nivel en caliente
            try:
                new_level = int(abc3_level)
            except Exception:
                new_level = _level
            if new_level != _level:
                _level = new_level
                configure_level()
                cv.putText(debug, f"Cambiado a nivel {_level}", (10, h-20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            header(debug, w, _level)
            progress(debug, i_curr, len(seq_names))

            # Terminado
            if done:
                msg = ("Nivel completado. Pulsa 'Siguiente nivel'." if _level in (1,2)
                       else f"Examen terminado. Puntaje: {round(score,1)}")
                (tw, th), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                cv.putText(debug, msg, ((w - tw)//2, h//2),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

                if _level == 3 and not finished_and_saved:
                    ok_s, err = _auto_guardar_lv3(score)
                    finished_and_saved = True
                    info = "Resultados guardados ✓" if ok_s else f"No se guardó: {err}"
                    cv.putText(debug, info, (10, h-20),
                               cv.FONT_HERSHEY_SIMPLEX, 0.6,
                               (0,255,0) if ok_s else (0,0,255), 2)

                abc3_state.update({
                    "level": _level, "idx": len(seq_names), "total": len(seq_names),
                    "current": "", "level_done": True, "show_refs": show_refs,
                    "waiting_ready": False, "left": 0.0 if _level==3 else None,
                    "score": float(score) if _level==3 else None,
                })
                _, buf = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                continue

            # L3: esperando ¿Listo?
            if waiting_start_l3:
                cv.putText(debug, "DIFÍCIL: Pulsa '¿Listo?' en la página.",
                           (10, 135), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)
                abc3_state.update({
                    "level": _level, "idx": i_curr, "total": len(seq_names),
                    "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                    "level_done": False, "show_refs": show_refs,
                    "waiting_ready": True, "left": L3_PER_LETTER_SEC, "score": float(score),
                })
                _, buf = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                waiting_start_l3 = not bool(lv3_ready_flag_abc3)
                if not waiting_start_l3:
                    per_letter_t0 = time.time()
                continue

            # Fin de secuencia
            if i_curr >= len(seq_names):
                done = True
                continue

            objetivo = seq_names[i_curr]
            objetivo_idx = name_to_idx_valid.get(objetivo.lower(), -1)
            target(debug, objetivo)

            # Detección + pred
            image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            image.flags.writeable = True

            winner_id = -1
            winner_votes = 0
            pred_txt = ""

            if results and results.multi_hand_landmarks:
                hl = largest_hand(results.multi_hand_landmarks, w, h)
                brect = calc_bounding_rect(debug, hl)
                lm = calc_landmark_list(debug, hl)
                feats = pre_process_landmark(lm)
                debug = draw_landmarks(debug, lm)

                cid, letra = safe_predict_label_for(feats)
                if (letra is not None) and (cid in valid_idxs):
                    pred_txt = (letra or '').strip().upper()
                    cv.putText(debug, pred_txt, (brect[0], brect[1]-10),
                               cv.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,0), 2)
                    vote_buf.append(cid)

                if len(vote_buf) >= 3:
                    winner_id, winner_votes = Counter(vote_buf).most_common(1)[0]
                else:
                    winner_id, winner_votes = (-1, 0)

            # HOLD + cronómetro
            now = time.time()
            correct_now = (winner_id == objetivo_idx and winner_votes >= VOTOS_MIN)

            if correct_now:
                if not holding:
                    holding = True
                    hold_t0 = now
                held = now - hold_t0
            else:
                holding = False
                held = 0.0

            if holding:
                frac = min(1.0, held / HOLD_SEC)
                cv.putText(debug, f"Sosteniendo correcto: {held:0.1f}s",
                           (10,165), cv.FONT_HERSHEY_SIMPLEX, 0.85, (40,220,40), 2)
                cv.rectangle(debug, (10,175), (10+int(300*frac),195), (40,220,40), -1)
                cv.rectangle(debug, (10,175), (310,195), (100,100,100), 1)
            elif pred_txt:
                cv.putText(debug, f"No coincide: {pred_txt}",
                           (10,165), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0,0,255), 2)

            # Cronómetro L3
            left_val = None
            if _level == 3:
                if per_letter_t0 == 0.0:
                    per_letter_t0 = time.time()
                elapsed = now - per_letter_t0
                left = max(0.0, L3_PER_LETTER_SEC - elapsed)
                left_val = left
                cv.putText(debug, f"Tiempo: {left:0.1f}s", (10,135),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)

                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0
                    per_letter_t0 = time.time()
                elif left <= 0.0:
                    score = max(0.0, score - penalty)
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0
                    per_letter_t0 = time.time()
            else:
                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0

            # Estado público
            abc3_state.update({
                "level": _level, "idx": i_curr, "total": len(seq_names),
                "current": (seq_names[i_curr] if i_curr < len(seq_names) else ""),
                "level_done": (i_curr >= len(seq_names)),
                "show_refs": show_refs, "waiting_ready": False,
                "left": (float(left_val) if _level==3 else None),
                "score": (float(score) if _level==3 else None),
            })

            # Emitir frame
            _, buf = cv.imencode('.jpg', debug)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

    finally:
        try: cap.release()
        except: pass

# ---------- Rutas ----------
@abc3_bp.route('/abc3')
@login_required_abc3
@role_required_abc3('estudiante')
def pagina_abc3():
    return render_template('abc3.html')

@abc3_bp.route('/video_abc3')
@login_required_abc3
@role_required_abc3('estudiante')
def video_abc3():
    return Response(gen_frames_abc3(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@abc3_bp.route('/abc3/next_level', methods=['POST'])
@login_required_abc3
@role_required_abc3('estudiante')
def abc3_next_level():
    global abc3_level
    abc3_level = 1 if abc3_level >= 3 else (abc3_level + 1)
    return ('', 204)

@abc3_bp.route('/abc3/ready', methods=['POST'])
@login_required_abc3
@role_required_abc3('estudiante')
def abc3_ready():
    global lv3_ready_flag_abc3
    lv3_ready_flag_abc3 = True
    return ('', 204)

@abc3_bp.route('/estado_letra_abc3')
@login_required_abc3
def estado_letra_abc3():
    default = {
        "level": int(abc3_level), "idx": 0, "total": 0, "current": "",
        "level_done": False, "show_refs": True,
        "waiting_ready": False, "left": None, "score": None,
    }
    try:
        st = dict(default); st.update(abc3_state or {})
    except Exception:
        st = default
    return jsonify(st)
