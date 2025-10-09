# abecedario.py
from flask import Blueprint, render_template, Response, jsonify, request, redirect, url_for, session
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
from stream_bridge import pull_jpeg
# --- NUEVOS IMPORTS PARA EXCEL ---
import io
from datetime import datetime, date
from flask import send_file
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter
from flask import Blueprint, render_template, Response, jsonify, request, redirect, url_for, session, stream_with_context

# ---------- Blueprint ----------
abecedario_bp = Blueprint("abecedario", __name__)

# ---------- Config ABC1 (labels/modelo base) ----------
LABELS_PATH = 'model/keypoint_classifier/ABC1_model/keypoint_classifier_label.csv'

# ---------- Estado Abecedario ----------
abecedario_level = 1        # 1=Fácil, 2=Medio, 3=Difícil (examen)
lv3_ready_flag   = False    # “¿Listo?” para L3
abecedario_state = {
    "level": 1, "idx": 0, "total": 0, "current": "",
    "level_done": False, "show_refs": True,
    "waiting_ready": False, "left": None, "score": None
}

# Mostrar/ocultar columnas BPM/Distancia en vistas
ABECEDARIO_SIN_BIO = True

# ---------- Seguridad local (evita import circular con app) ----------
from functools import wraps

def login_required_ab(f):
    @wraps(f)
    def wrap(*args, **kwargs):
        if 'usuario' in session:
            return f(*args, **kwargs)
        return redirect(url_for('login'))
    return wrap

def role_required_ab(*roles):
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

# ---------- Modelo y MediaPipe (local al módulo) ----------
try:
    classifier_abc1
except NameError:
    # Usa el modelo por defecto del proyecto (el mismo que ya usabas para ABC1)
    classifier_abc1 = KeyPointClassifier()


# ===== Ajustes de rendimiento =====
PROC_MAX_W = 640         # ancho max para procesar
PROC_MAX_H = 360         # alto max para procesar
JPEG_QUALITY = 65        # 60–70 = rapido y nitido
PROCESS_EVERY = 1        # procesa cada frame; prueba 2 si quieres aun mas FPS

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) 

# ---------- Labels ABC1 ----------
def load_labels_abc1():
    ensure_file(LABELS_PATH)
    out = []
    with open(LABELS_PATH, encoding='utf-8-sig') as f:
        for line in f:
            name = (line or '').strip()
            if name:
                out.append(name)
    return out

# ---------- Utils de fetch parcial (para CRUD) ----------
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

# ---------- Stream principal (migrado 1:1 de tu app) ----------
def gen_frames_abecedario(uid: str):
    """
    Abecedario SOLO con keypoint.csv (sin letras1/jo-ta) y SIN refs en frame.

    Niveles:
      LVL 1: orden a..i, hold≥1s, luego level_done=True
      LVL 2: shuffle, hold≥1s
      LVL 3: shuffle, sin refs, boton ¿Listo?, 5s/letra con hold≥1s.
             Autoguarda puntaje (0..100) en registros_abecedario1 (nombre, apellido, puntaje).
    """
    HOLD_SEC = 1.0
    WIN_VOTES = 7
    VOTOS_MIN = 4
    LV3_PER_LETTER_SEC = 5.0

    # pred segura con labels en rango
    labels = load_labels_abc1()
    def safe_predict_label(processed):
        try:
            cid = int(classifier_abc1(processed))
        except Exception:
            return -1, None
        if 0 <= cid < len(labels):
            return cid, labels[cid]
        return cid, None

    # autoguardado L3
    def _auto_guardar_lv3(score_value: float):
        try:
            u = session.get('usuario') or {}
            nombre = (u.get('nombre') or '').strip()
            apellido = (u.get('apellido') or '').strip()
            if not (nombre and apellido):
                return False, "Faltan nombre/apellido en sesion"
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

    # objetivos a..i que EXISTAN en labels
    main_labels = [(s or '').strip() for s in labels if (s or '').strip()]
    objetivo_lista = []
    low = [x.lower() for x in main_labels]
    for ch in list("abcdefghi"):
        if ch in low:
            objetivo_lista.append(ch)

    # cartel si no hay letras
    if not objetivo_lista:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "No hay letras a..i entrenadas en keypoint.csv.",
                   (20, 230), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv.putText(black, "Agrega etiquetas y entrena.", (20, 265),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        try:
            abecedario_state.update({
                "idx": 0, "total": 0, "current": "",
                "level_done": True, "show_refs": False,
                "waiting_ready": False, "left": None, "score": None,
            })
        except Exception:
            pass
        _, buf = cv.imencode('.jpg', black, [int(cv.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        for _ in range(180):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    name_to_idx = {s.lower(): i for i, s in enumerate(main_labels)}

    # helpers UI (sin acentos por putText)
    def draw_header(img, w, lvl):
        txt = {1:"LVL Facil", 2:"LVL Medio", 3:"LVL DIFICIL (examen)"}[lvl]
        cv.putText(img, f"Abecedario — {txt}", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        cv.line(img, (10, 36), (w-10, 36), (100,100,100), 1)

    def draw_progress(img, i_curr, total):
        cv.putText(img, f"Progreso: {i_curr}/{total}", (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 200), 2)

    def draw_target(img, ch):
        cv.putText(img, f"Letra objetivo: {ch.upper()}", (10, 95),
                   cv.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)

    # config por nivel
    try:
        _level = int(abecedario_level)
    except Exception:
        _level = 1

    def configure_level():
        nonlocal seq_names, seq_idxs, show_refs, timed_mode
        nonlocal i_curr, vote_buf, holding, hold_t0, done
        nonlocal score, penalty, per_letter_t0
        nonlocal waiting_start_lv3, finished_and_saved

        if _level == 1:
            seq_names = list(objetivo_lista); show_refs=True;  timed_mode=False
        elif _level == 2:
            seq_names = list(objetivo_lista); random.shuffle(seq_names); show_refs=True; timed_mode=False
        else:
            seq_names = list(objetivo_lista); random.shuffle(seq_names); show_refs=False; timed_mode=True

        seq_idxs = [name_to_idx[ch] for ch in seq_names]
        i_curr = 0; vote_buf = deque(maxlen=WIN_VOTES)
        holding=False; hold_t0=0.0; done=False
        score=100.0; penalty=(100.0/max(1,len(seq_names)))
        per_letter_t0=0.0
        waiting_start_lv3 = timed_mode and (not bool(lv3_ready_flag))
        finished_and_saved = False

        abecedario_state.update({
            "level": _level, "idx": 0, "total": len(seq_names),
            "current": (seq_names[0] if seq_names else ""), "level_done": False,
            "show_refs": show_refs, "waiting_ready": waiting_start_lv3,
            "left": (LV3_PER_LETTER_SEC if timed_mode else None),
            "score": (float(score) if timed_mode else None),
        })

    # vars runtime
    seq_names=[]; seq_idxs=[]
    show_refs=True; timed_mode=False
    i_curr=0; vote_buf=deque(maxlen=WIN_VOTES)
    holding=False; hold_t0=0.0; done=False
    score=100.0; penalty=0.0; per_letter_t0=0.0
    waiting_start_lv3=False; finished_and_saved=False

    configure_level()

    uid = str(uid or 'anon')

    def _wait_frame():
        """Bloquea hasta recibir un JPEG del uid y lo decodifica a BGR."""
        data = pull_jpeg(uid, timeout=5.0)
        if not data:
            return None
        arr = np.frombuffer(data, np.uint8)
        frame = cv.imdecode(arr, cv.IMREAD_COLOR)
        return frame

    frame_idx = 0  # para saltos opcionales de procesamiento

    try:
        while True:
            frame = _wait_frame()
            if frame is None:
                # Esperando camara del cliente
                black = np.zeros((PROC_MAX_H, PROC_MAX_W, 3), dtype=np.uint8)
                cv.putText(black, "Esperando la camara del navegador...", (18, int(PROC_MAX_H/2)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                _, buf = cv.imencode('.jpg', black, [int(cv.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                continue

            # === Redimension rapida para acelerar todo ===
            h0, w0 = frame.shape[:2]
            scale = min(PROC_MAX_W / w0, PROC_MAX_H / h0, 1.0)
            if scale < 1.0:
                new_w = int(w0 * scale)
                new_h = int(h0 * scale)
                frame = cv.resize(frame, (new_w, new_h), interpolation=cv.INTER_AREA)

            debug = frame.copy()
            h, w = debug.shape[:2]

            # cambio de nivel en caliente
            try:
                new_level = int(abecedario_level)
            except Exception:
                new_level = _level
            if new_level != _level:
                _level = new_level
                configure_level()
                cv.putText(debug, f"Cambiado a nivel {_level}", (10, h-20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            draw_header(debug, w, _level)
            draw_progress(debug, i_curr, len(seq_names))

            # terminado
            if i_curr >= len(seq_names) or done:
                done = True
                msg = ("Nivel completado. Pulsa 'Siguiente nivel' en la pagina."
                       if _level in (1,2) else f"Examen terminado. Puntaje: {round(score,1)}")
                (tw, th), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                cv.putText(debug, msg, ((w - tw)//2, h//2),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
                if _level == 3 and not finished_and_saved:
                    ok_s, err = _auto_guardar_lv3(score)
                    finished_and_saved = True
                    info = "Resultados guardados automaticamente ✓" if ok_s else f"No se pudo guardar: {err}"
                    cv.putText(debug, f"({info})", (10, h-20),
                               cv.FONT_HERSHEY_SIMPLEX, 0.6,
                               (0,255,0) if ok_s else (0,0,255), 2)
                abecedario_state.update({
                    "level": _level, "idx": len(seq_names), "total": len(seq_names),
                    "current": "", "level_done": True, "show_refs": show_refs,
                    "waiting_ready": False, "left": 0.0 if _level==3 else None,
                    "score": float(score) if _level==3 else None,
                })
                _, buf = cv.imencode('.jpg', debug, [int(cv.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                continue

            # L3: esperar “¿Listo?”
            if waiting_start_lv3:
                cv.putText(debug, "DIFICIL: Pulsa '¿Listo?' en la pagina para comenzar.",
                           (10, 135), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)
                abecedario_state.update({
                    "level": _level, "idx": i_curr, "total": len(seq_names),
                    "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                    "level_done": False, "show_refs": show_refs,
                    "waiting_ready": True, "left": LV3_PER_LETTER_SEC, "score": float(score),
                })
                _, buf = cv.imencode('.jpg', debug, [int(cv.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                waiting_start_lv3 = not bool(lv3_ready_flag)
                if not waiting_start_lv3:
                    per_letter_t0 = time.time()
                continue

            # objetivo actual
            objetivo_name = seq_names[i_curr]
            objetivo_idx  = seq_idxs[i_curr]
            draw_target(debug, objetivo_name)

            # ======= MediaPipe + pred (opcional: saltar frames) =======
            do_process = (PROCESS_EVERY <= 1) or (frame_idx % PROCESS_EVERY == 0)
            frame_idx += 1

            curr_winner_id = -1
            curr_winner_votes = 0
            pred_txt_show = ""

            if do_process:
                image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = hands.process(image)
                image.flags.writeable = True
            else:
                results = None  # reutilizarias estado anterior si lo guardas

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

            # hold + tiempo (L3)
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

            # barra hold / feedback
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

            # cronometro L3
            left_val = None
            if _level == 3:
                if per_letter_t0 == 0.0:
                    per_letter_t0 = time.time()
                elapsed = now - per_letter_t0
                left = max(0.0, LV3_PER_LETTER_SEC - elapsed)
                left_val = left
                cv.putText(debug, f"Tiempo: {left:0.1f}s", (10, 135),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 2)

                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0; per_letter_t0 = time.time()
                elif elapsed >= LV3_PER_LETTER_SEC:
                    score = max(0.0, score - penalty)
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0; per_letter_t0 = time.time()
            else:
                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0

            # publicar estado
            abecedario_state.update({
                "level": _level,
                "idx": i_curr,
                "total": len(seq_names),
                "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                "level_done": (i_curr >= len(seq_names)),
                "show_refs": (_level in (1,2)),
                "waiting_ready": False,
                "left": (float(left_val) if _level==3 else None),
                "score": (float(score) if _level==3 else None),
            })

            # emitir frame (JPEG rapido)
            _, buf = cv.imencode('.jpg', debug, [int(cv.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

    finally:
        pass



# ---------- Rutas Abecedario ----------
@abecedario_bp.route('/abecedario')
@login_required_ab
@role_required_ab('estudiante')
def pagina_abecedario():
    # La plantilla abecedario.html ya esperaba /estado_letra
    return render_template('abecedario.html')

# abecedario.py  (/video_abecedario)
# abecedario.py  (/video_abecedario)
@abecedario_bp.route('/video_abecedario')
@login_required_ab
@role_required_ab('estudiante')
def video_abecedario():
    u = session.get('usuario') or {}
    sid = str(session.get('brid_uid'))
    uid = f"{u.get('id')}-{sid}" if u.get('id') is not None else sid

    return Response(
        stream_with_context(gen_frames_abecedario(uid)),
        mimetype='multipart/x-mixed-replace; boundary=frame',
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache"
        }
    )


@abecedario_bp.route('/abecedario/next_level', methods=['POST'])
@login_required_ab
@role_required_ab('estudiante')
def abecedario_next_level():
    global abecedario_level
    abecedario_level = 1 if abecedario_level >= 3 else (abecedario_level + 1)
    return ('', 204)

@abecedario_bp.route('/abecedario/ready', methods=['POST'])
@login_required_ab
@role_required_ab('estudiante')
def abecedario_ready():
    global lv3_ready_flag
    lv3_ready_flag = True
    return ('', 204)

# Mantén la ruta EXACTA que usa tu front:
@abecedario_bp.route('/estado_letra')
@login_required_ab
def estado_letra():
    default = {
        "level": int(abecedario_level), "idx": 0, "total": 0, "current": "",
        "level_done": False, "show_refs": True,
        "waiting_ready": False, "left": None, "score": None,
    }
    st = dict(default); st.update(abecedario_state or {})
    return jsonify(st)

# ---------- Vistas de registros / CRUD ----------
@abecedario_bp.route('/ver_registros_abecedario')
@login_required_ab
@role_required_ab('docente','estudiante')
def ver_registros_abecedario():
    try:
        conn = get_connection()
        with conn.cursor() as c:
            if ABECEDARIO_SIN_BIO:
                c.execute("""SELECT id, nombre, apellido, puntaje, fecha
                             FROM registros_abecedario1
                             ORDER BY fecha DESC""")
            else:
                c.execute("""SELECT id, nombre, apellido, bpm, distancia, puntaje, fecha
                             FROM registros_abecedario1
                             ORDER BY fecha DESC""")
            registros = c.fetchall()
        return render_template("tabla_abecedario.html", registros=registros, sin_bio=ABECEDARIO_SIN_BIO)
    except Exception as e:
        print("❌ Error al obtener registros del abecedario:", e)
        return "Error al mostrar los registros."

@abecedario_bp.route('/guardar_resultados_abecedario', methods=['POST'])
@login_required_ab
@role_required_ab('estudiante')
def guardar_resultados_abecedario():
    try:
        u = session.get('usuario') or {}
        nombre = (u.get('nombre') or '').strip()
        apellido = (u.get('apellido') or '').strip()
        if not nombre or not apellido:
            return "Faltan datos de usuario en sesión (nombre/apellido).", 400

        puntaje = (request.form.get('puntaje') or session.get('abecedario_last_score', 100))
        puntaje = int(round(float(puntaje)))

        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""INSERT INTO registros_abecedario1 (nombre, apellido, puntaje)
                         VALUES (%s, %s, %s)""", (nombre, apellido, puntaje))
            conn.commit()
        return redirect(url_for('abecedario.ver_registros_abecedario'))
    except Exception as e:
        print(f"❌ Error al guardar resultados del abecedario: {e}")
        return "Error al guardar los resultados.", 500

# ---- CRUD simple (docente) ----
@abecedario_bp.route('/ab/list')
@login_required_ab
@role_required_ab('docente')
def ab_list():
    conn = get_connection()
    with conn.cursor() as c:
        if ABECEDARIO_SIN_BIO:
            c.execute("SELECT id, nombre, apellido, puntaje, fecha FROM registros_abecedario1 ORDER BY fecha DESC")
        else:
            c.execute("SELECT id, nombre, apellido, bpm, distancia, puntaje, fecha FROM registros_abecedario1 ORDER BY fecha DESC")
        data = c.fetchall()
    return render_template('crud_abecedario_list.html', registros=data, sin_bio=ABECEDARIO_SIN_BIO)

@abecedario_bp.route('/ab/new', methods=['GET','POST'])
@login_required_ab
@role_required_ab('docente')
def ab_new():
    if request.method == 'POST':
        nombre    = (request.form.get('nombre','').strip())
        apellido  = (request.form.get('apellido','').strip())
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
                c.execute("SELECT LAST_INSERT_ID()"); new_id = (c.fetchone() or [None])[0]

        if _is_fetch():
            r = _fetch_registro_abecedario(new_id)
            html = render_template('_fila_abecedario.html', r=r, sin_bio=ABECEDARIO_SIN_BIO)
            return jsonify(ok=True, id=new_id, html=html)
        return redirect(url_for('abecedario.ab_list'))

    return render_template('crud_abecedario_form.html', sin_bio=ABECEDARIO_SIN_BIO, registro=None)

@abecedario_bp.route('/ab/<int:rid>/edit', methods=['GET','POST'])
@login_required_ab
@role_required_ab('docente')
def ab_edit(rid):
    if request.method == 'POST':
        nombre    = (request.form.get('nombre','').strip())
        apellido  = (request.form.get('apellido','').strip())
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

        return redirect(url_for('abecedario.ab_list'))

    conn = get_connection()
    with conn.cursor() as c:
        c.execute("SELECT * FROM registros_abecedario1 WHERE id=%s", (rid,))
        reg = c.fetchone()
        if reg and not isinstance(reg, dict):
            cols = [d[0] for d in (c.description or [])]
            reg = dict(zip(cols, reg))
    return render_template('crud_abecedario_form.html', sin_bio=ABECEDARIO_SIN_BIO, registro=reg)

@abecedario_bp.route('/ab/<int:rid>/delete', methods=['POST'])
@login_required_ab
@role_required_ab('docente')
def ab_delete(rid):
    conn = get_connection()
    with conn.cursor() as c:
        c.execute("DELETE FROM registros_abecedario1 WHERE id=%s", (rid,))
        conn.commit()

    if _is_fetch():
        return jsonify(ok=True, id=rid)

    return redirect(url_for('abecedario.ab_list'))

@abecedario_bp.route('/abecedario/export_xlsx', methods=['GET', 'POST'])
@login_required_ab
@role_required_ab('docente','estudiante')
def ab_export_xlsx():
    """
    Exporta a Excel:
      - GET  => todas las filas
      - POST => espera JSON {"ids": [1,2,3,...]} para exportar solo visibles
    """
    # 1) Leer ids (si enviaron visibles)
    ids = None
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        ids = data.get('ids') or None
        if ids:
            try:
                ids = [int(x) for x in ids if str(x).isdigit()]
            except Exception:
                ids = None

    # 2) Traer datos desde la BD
    conn = get_connection()
    with conn.cursor() as c:
        if ABECEDARIO_SIN_BIO:
            cols = ['id', 'nombre', 'apellido', 'puntaje', 'fecha']
            base_sql = "SELECT id, nombre, apellido, puntaje, fecha FROM registros_abecedario1"
        else:
            cols = ['id', 'nombre', 'apellido', 'bpm', 'distancia', 'puntaje', 'fecha']
            base_sql = "SELECT id, nombre, apellido, bpm, distancia, puntaje, fecha FROM registros_abecedario1"

        if ids:
            ph = ",".join(["%s"] * len(ids))
            sql = f"{base_sql} WHERE id IN ({ph}) ORDER BY fecha DESC"
            c.execute(sql, ids)
        else:
            sql = f"{base_sql} ORDER BY fecha DESC"
            c.execute(sql)

        rows = c.fetchall()

    # 3) Construir el Excel con openpyxl
    wb = Workbook()
    ws = wb.active
    ws.title = "Registros Abecedario"

    # Encabezados
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="4F46E5")  # indigo
    align_center = Alignment(horizontal="center", vertical="center")
    thin = Side(style="thin", color="CCCCCC")
    border_all = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Escribir header
    for j, h in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=j, value=h.upper())
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = align_center
        cell.border = border_all

    # Escribir filas
    for i, r in enumerate(rows, start=2):
        for j, key in enumerate(cols, start=1):
            val = r.get(key)
            # Fecha: si viene datetime, la dejamos como fecha; si es str, la escribimos tal cual
            if key == "fecha" and isinstance(val, (datetime, date)):
                cell = ws.cell(row=i, column=j, value=val)
                # Si tiene hora, formato con hora; si no, solo fecha
                cell.number_format = "yyyy-mm-dd hh:mm" if isinstance(val, datetime) else "yyyy-mm-dd"
            else:
                ws.cell(row=i, column=j, value=val)

    # Tabla con estilo + autofiltro
    last_row = ws.max_row
    last_col = ws.max_column
    ref = f"A1:{get_column_letter(last_col)}{last_row}"
    table = Table(displayName="TablaAbecedario", ref=ref)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium9",
        showFirstColumn=False, showLastColumn=False,
        showRowStripes=True, showColumnStripes=False
    )
    ws.add_table(table)
    ws.freeze_panes = "A2"

    # Bordes y alineación ligera para celdas de datos
    for i in range(2, last_row + 1):
        for j in range(1, last_col + 1):
            cell = ws.cell(row=i, column=j)
            cell.border = border_all
            if cols[j-1] in ("id", "puntaje", "bpm", "distancia"):
                cell.alignment = Alignment(horizontal="center")

    # Ajuste de anchos
    for j, key in enumerate(cols, start=1):
        # ancho = max largo entre header y celdas de esa columna
        header_len = len(str(ws.cell(row=1, column=j).value or ""))
        max_len = header_len
        for i in range(2, last_row + 1):
            txt = ws.cell(row=i, column=j).value
            txt_len = len(str(txt)) if txt is not None else 0
            if txt_len > max_len:
                max_len = txt_len
        ws.column_dimensions[get_column_letter(j)].width = min(max_len + 2, 40)

    # 4) Devolver como attachment
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)

    # Flask >=2.0 usa download_name; si tu versión es antigua, cambia a attachment_filename
    return send_file(
        buf,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name="registros_abecedario.xlsx"
    )

