# abc3.py
from flask import Blueprint, render_template, Response, jsonify, session, request, redirect, url_for
import time, random, csv as _csv
from collections import deque, Counter
import cv2 as cv
import numpy as np
import mediapipe as mp
import os, math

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
      - Usa clases válidas (presentes en ABC3.csv + ABC3_label.csv).
      - Niveles: 1 (orden), 2 (shuffle), 3 (examen cronometrado).
      - HOLD 1s con ventana de votos.
      - En L3 guarda puntaje en registros_abc3.
      - OBJETIVO ESPECIAL 'z': tocar 4 puntos (TL->TR->BL->BR) que forman una Z (sin líneas),
        pequeño y a la derecha del frame. Las referencias se envían al HTML vía 'ref_url'.
    """
    HOLD_SEC = 1.0
    WIN_VOTES = 7
    VOTOS_MIN = 4
    L3_PER_LETTER_SEC = 5.0
    Z_DOT_HOLD_SEC = 0.25  # tiempo mínimo de toque por punto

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

    # Forzar que 'z' esté en la secuencia aunque no exista en el modelo
    if 'z' not in [o.lower() for o in objetivos]:
        objetivos.append('z')

    # Predicción segura
    def safe_predict_label_for(processed):
        try:
            cid = int(classifier_abc3(processed))
        except Exception:
            return -1, None
        if 0 <= cid < len(labels_norm):
            return cid, labels_norm[cid]
        return cid, None

    # -------- Helpers UI --------
    def header(img, w, lvl):
        txt = {1:"LVL Fácil",2:"LVL Medio",3:"LVL DÍFICIL (examen)"}[lvl]
        cv.putText(img, f"ABC3 — {txt}", (10,30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        cv.line(img, (10,36), (w-10,36), (100,100,100), 1)

    def progress(img, i, total):
        cv.putText(img, f"Progreso: {i}/{total}", (10,60), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,200), 2)

    def target(img, name):
        label = "TRAZA Z (4 puntos)" if name.lower() == 'z' else f"Objetivo: {name.upper()}"
        cv.putText(img, label, (10,95), cv.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 2)

    # -------- Referencias: solo resolvemos URL para el HTML --------
    ref_url_cache = {}
    def _find_ref_url(name: str):
        key = (name or '').strip().lower()
        if not key:
            return None
        if key in ref_url_cache:
            return ref_url_cache[key]
        base = os.path.join('static', 'imagenes_abc3')
        for stem in (key, key.upper()):
            for ext in ('.png', '.jpg', '.jpeg', '.webp'):
                p = os.path.join(base, stem + ext)
                if os.path.exists(p):
                    ref_url_cache[key] = f"/static/imagenes_abc3/{stem}{ext}"
                    return ref_url_cache[key]
        ref_url_cache[key] = None
        return None

    # -------- Z de 4 puntos (sin líneas) --------
    def _draw_z_dots(img, rect, phase, hold_frac):
        """rect=(lx,ty,rx,by) ; phase=0..4 ; hold_frac=0..1 progreso del toque actual."""
        (lx, ty, rx, by) = rect
        P1 = (lx, ty)     # top-left
        P2 = (rx, ty)     # top-right
        P3 = (lx, by)     # bottom-left
        P4 = (rx, by)     # bottom-right
        pts = [P1, P2, P3, P4]

        col_done = (40,220,40)
        col_curr = (0,215,255)
        col_idle = (150,150,150)
        r = 8

        for i,(x,y) in enumerate(pts):
            if i < phase:
                cv.circle(img, (x,y), r+2, col_done, -1)
            elif i == phase:
                cv.circle(img, (x,y), r+2, col_curr, 2)
                cv.ellipse(img, (x,y), (r+6, r+6), -90, 0, max(0,int(360*hold_frac)), col_curr, 2)
            else:
                cv.circle(img, (x,y), r+2, col_idle, 2)

        # barra simple de progreso
        x0, y0 = 10, 165
        cv.putText(img, f"Puntos Z: {min(phase,4)}/4", (x0, y0-5),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (200,255,200), 2)
        frac = min(1.0, phase/4.0)
        cv.rectangle(img, (x0,y0), (x0+int(300*frac), y0+20), (40,220,40), -1)
        cv.rectangle(img, (x0,y0), (x0+300, y0+20), (100,100,100), 1)

    # -------- Autoguardado L3 --------
    def _auto_guardar_lv3(score_value: float):
        try:
            u = session.get('usuario') or {}
            nombre   = (u.get('nombre') or '').strip()
            apellido = (u.get('apellido') or '').strip()
            uid      = u.get('id', None)
            if not (nombre and apellido):
                return False, "Faltan nombre/apellido en sesión"
            puntaje_int = int(round(float(score_value)))
            conn = get_connection()
            with conn.cursor() as c:
                if uid is not None:
                    c.execute("""INSERT INTO registros_abc3 (usuario_id, nombre, apellido, puntaje)
                                 VALUES (%s, %s, %s, %s)""", (uid, nombre, apellido, puntaje_int))
                else:
                    c.execute("""INSERT INTO registros_abc3 (nombre, apellido, puntaje)
                                 VALUES (%s, %s, %s)""", (nombre, apellido, puntaje_int))
                conn.commit()
            try: conn.close()
            except: pass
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
        nonlocal z_phase, prev_obj, dot_hold_t0

        seq_names = list(objetivos)
        if _level in (2, 3):
            if 'z' in seq_names:
                seq_names.remove('z')
                random.shuffle(seq_names)
                seq_names.append('z')
            else:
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

        # estado Z
        z_phase = 0
        prev_obj = None
        dot_hold_t0 = 0.0

        # ref_url inicial
        ref_first = _find_ref_url(seq_names[0].lower()) if (seq_names and show_refs) else None
        abc3_state.update({
            "level": _level, "idx": 0, "total": len(seq_names),
            "current": (seq_names[0] if seq_names else ""), "level_done": False,
            "show_refs": show_refs, "waiting_ready": waiting_start_l3,
            "left": (L3_PER_LETTER_SEC if timed_mode else None),
            "score": (float(score) if timed_mode else None),
            "ref_url": ref_first,
        })

    # Vars runtime
    seq_names=[]; seq_idxs=[]
    show_refs=True; timed_mode=False
    i_curr=0; vote_buf=deque(maxlen=WIN_VOTES)
    holding=False; hold_t0=0.0; done=False
    score=100.0; penalty=0.0; per_letter_t0=0.0
    waiting_start_l3=False; finished_and_saved=False

    # estado Z
    z_phase=0; prev_obj=None; dot_hold_t0=0.0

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
                    "ref_url": None,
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
                    "ref_url": None,  # en L3 no mostramos referencia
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
            objetivo_lower = (objetivo or '').lower()

            # reset de estado Z al cambiar de objetivo
            if prev_obj != objetivo_lower:
                prev_obj = objetivo_lower
                z_phase = 0
                dot_hold_t0 = 0.0

            target(debug, objetivo)

            # Detección + pred (siempre calculamos mano para el punto verde)
            image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            image.flags.writeable = True

            # ---------- MODO ESPECIAL: 'Z' de 4 puntos ----------
            if objetivo_lower == 'z':
                # Z pequeña a la derecha, cerca del área de puntaje
                Z_W = int(w * 0.22)
                Z_H = int(h * 0.22)
                left = max(10, w - 20 - Z_W)               # pegado a la derecha con margen
                top  = min(h - 30 - Z_H, int(h * 0.55))    # a media altura/derecha
                right  = min(w-10, left + Z_W)
                bottom = min(h-30, top + Z_H)
                rect = (left, top, right, bottom)

                # punto verde (índice)
                x8 = y8 = None
                if results and results.multi_hand_landmarks:
                    hl = largest_hand(results.multi_hand_landmarks, w, h)
                    lm = calc_landmark_list(debug, hl)
                    debug = draw_landmarks(debug, lm)
                    try:
                        x8, y8 = lm[8]
                        cv.circle(debug, (x8, y8), 8, (0,255,0), -1)
                    except Exception:
                        pass

                # 4 puntos en orden TL->TR->BL->BR
                (lx, ty, rx, by) = rect
                pts = [(lx,ty), (rx,ty), (lx,by), (rx,by)]

                # umbral de toque relativo al tamaño de la Z
                thr = max(12, int(min(Z_W, Z_H) * 0.25))

                # lógica de toque
                hold_frac = 0.0
                if x8 is not None and y8 is not None and z_phase < 4:
                    tx, ty2 = pts[z_phase]
                    dist = math.hypot(x8 - tx, y8 - ty2)
                    now = time.time()
                    if dist <= thr:
                        if dot_hold_t0 == 0.0:
                            dot_hold_t0 = now
                        hold_frac = min(1.0, (now - dot_hold_t0) / Z_DOT_HOLD_SEC)
                        if (now - dot_hold_t0) >= Z_DOT_HOLD_SEC:
                            z_phase += 1
                            dot_hold_t0 = 0.0
                            hold_frac = 0.0
                            if z_phase >= 4:
                                # Z completada
                                i_curr += 1
                                vote_buf.clear()
                                holding=False; hold_t0=0.0
                                z_phase = 0; dot_hold_t0 = 0.0
                                if timed_mode:
                                    per_letter_t0 = time.time()
                    else:
                        dot_hold_t0 = 0.0
                        hold_frac = 0.0

                # dibujar feedback de puntos
                _draw_z_dots(debug, rect, z_phase, hold_frac)

                # Cronómetro L3
                left_val = None
                if _level == 3:
                    if per_letter_t0 == 0.0:
                        per_letter_t0 = time.time()
                    elapsed = time.time() - per_letter_t0
                    left = max(0.0, L3_PER_LETTER_SEC - elapsed)
                    left_val = left
                    cv.putText(debug, f"Tiempo: {left:0.1f}s", (10,135),
                               cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)
                    if left <= 0.0:
                        score = max(0.0, score - penalty)
                        i_curr += 1
                        vote_buf.clear()
                        z_phase = 0; dot_hold_t0 = 0.0
                        per_letter_t0 = time.time()

                # Estado público y emitir frame
                abc3_state.update({
                    "level": _level, "idx": i_curr, "total": len(seq_names),
                    "current": (seq_names[i_curr] if i_curr < len(seq_names) else ""),
                    "level_done": (i_curr >= len(seq_names)),
                    "show_refs": show_refs, "waiting_ready": False,
                    "left": (float(left_val) if _level==3 else None),
                    "score": (float(score) if _level==3 else None),
                    "ref_url": (_find_ref_url(objetivo_lower) if show_refs else None),
                })
                _, buf = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                continue
            # ---------- FIN MODO Z ----------

            # Resto de letras (clasificación normal)
            objetivo_idx = name_to_idx_valid.get(objetivo_lower, -1)

            winner_id = -1
            winner_votes = 0
            pred_txt = ""
            if results and results.multi_hand_landmarks:
                hl = largest_hand(results.multi_hand_landmarks, w, h)
                brect = calc_bounding_rect(debug, hl)
                lm = calc_landmark_list(debug, hl)
                feats = pre_process_landmark(lm)
                debug = draw_landmarks(debug, lm)

                # punto verde índice
                try:
                    x8, y8 = lm[8]
                    cv.circle(debug, (x8, y8), 8, (0,255,0), -1)
                except Exception:
                    pass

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
                "ref_url": (_find_ref_url(objetivo_lower) if show_refs else None),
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

# ---------- CRUD ABC3 (igual estilo que ABC2) ----------
@abc3_bp.route('/abc3/list')
@login_required_abc3
@role_required_abc3('docente','estudiante')
def abc3_list():
    conn = get_connection()
    with conn.cursor() as c:
        c.execute("""
            SELECT id, nombre, apellido, puntaje, fecha
            FROM registros_abc3
            ORDER BY fecha DESC
        """)
        rows = c.fetchall()
        cols = [d[0] for d in (c.description or [])]
    if rows and not isinstance(rows[0], dict):
        registros = [dict(zip(cols, r)) for r in rows]
    else:
        registros = rows or []
    return render_template('crud_abc3_list.html', registros=registros)

@abc3_bp.route('/abc3/new', methods=['GET','POST'])
@login_required_abc3
@role_required_abc3('docente')
def abc3_new():
    if request.method == 'POST':
        nombre   = (request.form.get('nombre') or '').strip()
        apellido = (request.form.get('apellido') or '').strip()
        puntaje  = int(request.form.get('puntaje') or 0)
        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""
                INSERT INTO registros_abc3 (nombre, apellido, puntaje)
                VALUES (%s, %s, %s)
            """, (nombre, apellido, puntaje))
            conn.commit()
        return redirect(url_for('abc3.abc3_list'))
    return render_template('crud_abc3_form.html', registro=None)

@abc3_bp.route('/abc3/<int:rid>/edit', methods=['GET','POST'])
@login_required_abc3
@role_required_abc3('docente')
def abc3_edit(rid):
    if request.method == 'POST':
        nombre   = (request.form.get('nombre') or '').strip()
        apellido = (request.form.get('apellido') or '').strip()
        puntaje  = int(request.form.get('puntaje') or 0)
        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""
                UPDATE registros_abc3
                SET nombre=%s, apellido=%s, puntaje=%s
                WHERE id=%s
            """, (nombre, apellido, puntaje, rid))
            conn.commit()
        return redirect(url_for('abc3.abc3_list'))

    conn = get_connection()
    with conn.cursor() as c:
        c.execute("SELECT * FROM registros_abc3 WHERE id=%s", (rid,))
        reg = c.fetchone()
        if reg and not isinstance(reg, dict):
            cols = [d[0] for d in (c.description or [])]
            reg = dict(zip(cols, reg))
    return render_template('crud_abc3_form.html', registro=reg)

@abc3_bp.route('/abc3/<int:rid>/delete', methods=['POST'])
@login_required_abc3
@role_required_abc3('docente')
def abc3_delete(rid):
    conn = get_connection()
    with conn.cursor() as c:
        c.execute("DELETE FROM registros_abc3 WHERE id=%s", (rid,))
        conn.commit()
    return redirect(url_for('abc3.abc3_list'))

# Guardado vía fetch si quieres usarlo desde el front en L3 (opcional)
@abc3_bp.route('/abc3/guardar', methods=['POST'])
@login_required_abc3
@role_required_abc3('estudiante')
def abc3_guardar():
    data = request.get_json(silent=True) or {}
    score = data.get('score', None)
    if score is None:
        return ("Falta 'score'.", 400)

    u   = session.get('usuario') or {}
    uid = u.get('id', None)
    nom = (u.get('nombre') or '').strip()
    ape = (u.get('apellido') or '').strip()

    try:
        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""
                INSERT INTO registros_abc3 (usuario_id, nombre, apellido, puntaje, fecha)
                VALUES (%s, %s, %s, %s, NOW())
            """, (uid, nom, ape, int(round(float(score)))))
            conn.commit()
        return ('', 204)
    except Exception as e:
        return (f"No se pudo guardar: {e}", 500)

from datetime import datetime
import csv, io

@abc3_bp.route('/abc3/export.csv')
@login_required_abc3
@role_required_abc3('docente')
def abc3_export_csv():
    # --- Filtros opcionales por querystring ---
    # ?desde=2025-10-01&hasta=2025-10-31&min=60&max=100
    f_ini = (request.args.get('desde') or '').strip()   # YYYY-MM-DD
    f_fin = (request.args.get('hasta') or '').strip()   # YYYY-MM-DD
    min_score = request.args.get('min', type=int)       # puntaje mínimo
    max_score = request.args.get('max', type=int)       # puntaje máximo

    # --- Armar consulta con filtros seguros ---
    sql = """
        SELECT id, usuario_id, nombre, apellido, puntaje, fecha
        FROM registros_abc3
        WHERE 1=1
    """
    params = []
    if f_ini:
        sql += " AND fecha >= %s"
        params.append(f_ini + " 00:00:00")
    if f_fin:
        sql += " AND fecha <= %s"
        params.append(f_fin + " 23:59:59")
    if min_score is not None:
        sql += " AND puntaje >= %s"
        params.append(min_score)
    if max_score is not None:
        sql += " AND puntaje <= %s"
        params.append(max_score)

    sql += " ORDER BY fecha DESC"

    # --- Ejecutar y normalizar filas a dict ---
    conn = get_connection()
    with conn.cursor() as c:
        c.execute(sql, tuple(params))
        rows = c.fetchall()
        cols = [d[0] for d in (c.description or [])]
    try: conn.close()
    except: pass

    if rows and not isinstance(rows[0], dict):
        registros = [dict(zip(cols, r)) for r in rows]
    else:
        registros = rows or []

    # --- Construir CSV en memoria (UTF-8 BOM + sep=,) ---
    now = datetime.now()
    ts_humano = now.strftime('%Y-%m-%d %H:%M:%S')
    ts_file   = now.strftime('%Y%m%d_%H%M%S')

    buf = io.StringIO()
    # BOM para Excel + pista de separador
    buf.write('\ufeff')
    buf.write('sep=,\n')

    w = csv.writer(buf, quoting=csv.QUOTE_MINIMAL, lineterminator='\n')

    # Metadatos (primeras filas “tipo reporte”)
    filtros = f"desde={f_ini or ''}; hasta={f_fin or ''}; min={'' if min_score is None else min_score}; max={'' if max_score is None else max_score}"
    w.writerow(['Reporte', 'Registros ABC3'])
    w.writerow(['Generado', ts_humano])
    w.writerow(['Filtros', filtros])
    w.writerow([])

    # Encabezados legibles
    w.writerow(['ID', 'Usuario', 'Nombre', 'Apellido', 'Puntaje', 'Fecha'])

    # Filas
    total = 0
    suma_p = 0
    for r in registros:
        total += 1
        try:
            suma_p += int(r.get('puntaje') or 0)
        except:
            pass
        w.writerow([
            r.get('id'),
            r.get('usuario_id') if (r.get('usuario_id') is not None) else '',
            r.get('nombre'),
            r.get('apellido'),
            r.get('puntaje'),
            r.get('fecha')      # si es datetime, Python lo serializa bonito
        ])

    # Resumen
    w.writerow([])
    prom = (suma_p / total) if total else 0
    w.writerow(['Totales', '', '', '', f'Promedio={prom:.2f}', f'Registros={total}'])

    csv_data = buf.getvalue()
    filename = f'registros_ABC3_{ts_file}.csv'

    return Response(
        csv_data,
        mimetype='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'}
    )


from datetime import datetime
import io
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

@abc3_bp.route('/abc3/export.xlsx')
@login_required_abc3
@role_required_abc3('docente')
def abc3_export_xlsx():
    # --- Filtros (opcionales) ---
    f_ini = (request.args.get('desde') or '').strip()   # YYYY-MM-DD
    f_fin = (request.args.get('hasta') or '').strip()   # YYYY-MM-DD
    min_score = request.args.get('min', type=int)
    max_score = request.args.get('max', type=int)

    # --- Query con filtros seguros ---
    sql = """
        SELECT id, usuario_id, nombre, apellido, puntaje, fecha
        FROM registros_abc3
        WHERE 1=1
    """
    params = []
    if f_ini:
        sql += " AND fecha >= %s"; params.append(f_ini + " 00:00:00")
    if f_fin:
        sql += " AND fecha <= %s"; params.append(f_fin + " 23:59:59")
    if min_score is not None:
        sql += " AND puntaje >= %s"; params.append(min_score)
    if max_score is not None:
        sql += " AND puntaje <= %s"; params.append(max_score)
    sql += " ORDER BY fecha DESC"

    conn = get_connection()
    with conn.cursor() as c:
        c.execute(sql, tuple(params))
        rows = c.fetchall()
        cols = [d[0] for d in (c.description or [])]
    try: conn.close()
    except: pass

    if rows and not isinstance(rows[0], dict):
        registros = [dict(zip(cols, r)) for r in rows]
    else:
        registros = rows or []

    # --- Construir XLSX ---
    wb = Workbook()
    ws = wb.active
    ws.title = "Registros ABC3"

    # Cols y encabezados
    headers = ['ID','Usuario','Nombre','Apellido','Puntaje','Fecha']
    col_widths = [8,10,22,22,10,20]

    # Título y metadatos
    title = "Registros ABC3"
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    filtros = f"desde={f_ini or ''}; hasta={f_fin or ''}; min={'' if min_score is None else min_score}; max={'' if max_score is None else max_score}"

    ws['A1'] = title
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    ws['A1'].font = Font(bold=True, size=14)
    ws['A1'].alignment = Alignment(horizontal='center')

    ws['A2'] = "Generado"; ws['B2'] = ts
    ws['A3'] = "Filtros";  ws['B3'] = filtros

    # Encabezados de tabla
    header_row = 5
    for j, h in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=j, value=h)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="4B5563")
        cell.alignment = Alignment(horizontal="center")
        cell.border = Border(left=Side(style='thin', color="DDDDDD"),
                             right=Side(style='thin', color="DDDDDD"),
                             top=Side(style='thin', color="DDDDDD"),
                             bottom=Side(style='thin', color="DDDDDD"))

    # Datos
    data_row_start = header_row + 1
    r_idx = data_row_start
    suma = 0
    for r in registros:
        row_values = [
            r.get('id'),
            r.get('usuario_id') if (r.get('usuario_id') is not None) else '',
            r.get('nombre'),
            r.get('apellido'),
            int(r.get('puntaje') or 0),
            r.get('fecha'),
        ]
        for j, val in enumerate(row_values, start=1):
            cell = ws.cell(row=r_idx, column=j, value=val)
            # Estética básica
            if j in (1,2,5):  # numéricos
                cell.alignment = Alignment(horizontal="center")
            elif j == 6:       # fecha
                # Si es datetime, formato; si es str lo deja como texto legible
                if isinstance(val, datetime):
                    cell.number_format = "yyyy-mm-dd hh:mm:ss"
                cell.alignment = Alignment(horizontal="center")
        suma += int(r.get('puntaje') or 0)
        r_idx += 1

    last_row = max(r_idx - 1, header_row)

    # Tabla con estilo
    if last_row >= header_row:
        ref = f"A{header_row}:F{last_row}"
        table = Table(displayName="RegistrosABC3", ref=ref)
        style = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True, showColumnStripes=False)
        table.tableStyleInfo = style
        ws.add_table(table)

    # Promedio y total (debajo de la tabla)
    summary_row = last_row + 2
    total = max(0, last_row - header_row)
    prom = (suma/total) if total else 0
    ws.cell(row=summary_row,   column=1, value="Resumen").font = Font(bold=True)
    ws.cell(row=summary_row+1, column=5, value=f"Promedio={prom:.2f}")
    ws.cell(row=summary_row+1, column=6, value=f"Registros={total}")

    # Ancho de columnas y congelar panel
    for i, w in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = ws.cell(row=data_row_start, column=1)

    # Salida
    bio = io.BytesIO()
    wb.save(bio)
    bio.seek(0)
    filename = f'registros_ABC3_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
    return Response(
        bio.getvalue(),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )
