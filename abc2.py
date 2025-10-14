# abc2.py
from flask import Blueprint, render_template, Response, jsonify, request, redirect, url_for, session
import time, random, csv as _csv, os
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
abc2_bp = Blueprint("abc2", __name__)

# ---------- Config Rutas ABC2 ----------
ABC2_LABELS_PATH = 'model/keypoint_classifier/ABC2_model/ABC2_label.csv'
ABC2_CSV_PATH    = 'model/keypoint_classifier/ABC2_model/ABC2.csv'
ABC2_TFLITE_PATH = 'model/keypoint_classifier/ABC2_model/ABC2.tflite'

# ---------- Estado ABC2 ----------
abc2_level = 1                 # 1=Fácil, 2=Medio, 3=Difícil
lv3_ready_flag_abc2 = False    # “¿Listo?” L3
abc2_state = {
    "level": 1, "idx": 0, "total": 0, "current": "",
    "level_done": False, "show_refs": True,
    "waiting_ready": False, "left": None, "score": None
}

# ---------- Seguridad (local, sin import circular) ----------
from functools import wraps
from flask import redirect

def login_required_abc2(f):
    @wraps(f)
    def wrap(*args, **kwargs):
        if 'usuario' in session:
            return f(*args, **kwargs)
        return redirect(url_for('login'))
    return wrap

def role_required_abc2(*roles):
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

# ---------- Modelo y MediaPipe locales (auto-contenido) ----------
try:
    classifier_abc2
except NameError:
    classifier_abc2 = KeyPointClassifier(model_path=ABC2_TFLITE_PATH)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ---------- Labels ABC2 ----------
def load_labels_abc2():
    ensure_file(ABC2_LABELS_PATH)
    out = []
    with open(ABC2_LABELS_PATH, encoding='utf-8-sig', newline='') as f:
        r = _csv.reader(f)
        for row in r:
            if not row:
                continue
            name = (row[0] if isinstance(row, list) else str(row)).strip()
            if name:
                out.append(name)
    return out

def _trained_label_indices(csv_path):
    ensure_file(csv_path)
    seen = set()
    try:
        with open(csv_path, newline='') as f:
            rr = _csv.reader(f)
            for row in rr:
                if not row: continue
                try: seen.add(int(row[0]))
                except: pass
    except Exception:
        pass
    return seen

# ---------- Stream principal (copiamos tu lógica) ----------
def gen_frames_abc2():
    """
    Tu misma lógica ABC2:
      - objetivos desde ABC2.csv que existan en ABC2_label.csv
      - 'J' = JO -> TA con HOLD
      - niveles 1..3 (L3 cronometrado) y autoguardado a registros_abc2
    """
    HOLD_SEC = 1.0
    WIN_VOTES = 7
    VOTOS_MIN = 4
    L3_PER_LETTER_SEC = 5.0

    def predict_label(processed, labels_norm):
        try:
            cid = int(classifier_abc2(processed))
        except Exception:
            return -1, None
        if 0 <= cid < len(labels_norm):
            return cid, labels_norm[cid]
        return cid, None

    def _guardar_abc2(score_value: float, usuario_id=None):
        try:
            u = session.get('usuario') or {}
            nombre   = (u.get('nombre') or '').strip()
            apellido = (u.get('apellido') or '').strip()
            if not (nombre and apellido):
                return False, "Faltan nombre/apellido en sesión"
            puntaje_int = int(round(float(score_value)))
            conn = get_connection()
            with conn.cursor() as c:
                if usuario_id is not None:
                    c.execute("""
                        INSERT INTO registros_abc2 (usuario_id, nombre, apellido, puntaje)
                        VALUES (%s, %s, %s, %s)
                    """, (int(usuario_id), nombre, apellido, puntaje_int))
                else:
                    c.execute("""
                        INSERT INTO registros_abc2 (nombre, apellido, puntaje)
                        VALUES (%s, %s, %s)
                    """, (nombre, apellido, puntaje_int))
            conn.commit()
            try: conn.close()
            except: pass
            return True, None
        except Exception as e:
            return False, str(e)

    labels_abc2 = load_labels_abc2()
    labels_norm = [(s or '').strip() for s in labels_abc2 if (s or '').strip()]
    trained_idxs = _trained_label_indices(ABC2_CSV_PATH)
    valid_idxs = sorted(i for i in trained_idxs if 0 <= i < len(labels_norm))

    if not valid_idxs:
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(black, "ABC2: No hay clases válidas (CSV/labels).", (20, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        _, buf = cv.imencode('.jpg', black)
        for _ in range(240):
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        return

    name_to_idx_valid = {labels_norm[i].lower(): i for i in valid_idxs}
    objetivos_all     = [labels_norm[i].lower() for i in valid_idxs]

    JO_IDX = name_to_idx_valid.get('jo')
    TA_IDX = name_to_idx_valid.get('ta')
    HAS_JO_TA = (JO_IDX in valid_idxs) and (TA_IDX in valid_idxs)

    if HAS_JO_TA:
        objetivos = ['j'] + [x for x in objetivos_all if x not in ('jo','ta')]
    else:
        objetivos = [x for x in objetivos_all if x not in ('jo','ta')]

    try:
        _level = int(abc2_level)
    except Exception:
        _level = 1

    def header(img, w, lvl):
        txt = {1:"LVL Fácil",2:"LVL Medio",3:"LVL DÍFICIL (examen)"}[lvl]
        cv.putText(img, f"ABC2 — {txt}", (10,30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        cv.line(img, (10,36), (w-10,36), (100,100,100), 1)

    def progress(img, i, total):
        cv.putText(img, f"Progreso: {i}/{total}", (10,60), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,200), 2)

    def target(img, name, jo_done=False, ta_done=False):
        if name.lower() == 'j' and HAS_JO_TA:
            cv.putText(img, "Objetivo: J (JO + TA)", (10,95), cv.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 2)
            cv.putText(img, f"Secuencia: JO [{'✓' if jo_done else '…'}] → TA [{'✓' if ta_done else '…'}]",
                       (10,125), cv.FONT_HERSHEY_SIMPLEX, 0.8, (200,255,200), 2)
        else:
            cv.putText(img, f"Objetivo: {name.upper()}", (10,95), cv.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 2)

    # --- configurar nivel ---
    def configure_level():
        nonlocal seq_names, seq_idxs, show_refs, timed_mode
        nonlocal i_curr, vote_buf, holding, hold_t0, done
        nonlocal score, penalty, per_letter_t0, waiting_start_l3, finished_and_saved
        nonlocal j_phase, j_hold_t0, j_vote_buf, j_jo_done, j_ta_done

        seq_names = list(objetivos)
        if _level in (2, 3):
            if seq_names and seq_names[0].lower() == 'j':
                tail = seq_names[1:]; random.shuffle(tail); seq_names = [seq_names[0]] + tail
            else:
                random.shuffle(seq_names)
        show_refs = (_level in (1, 2))
        timed_mode = (_level == 3)
        seq_idxs = [name_to_idx_valid.get(n, -1) for n in seq_names]

        i_curr = 0; vote_buf = deque(maxlen=WIN_VOTES)
        holding = False; hold_t0 = 0.0; done = False
        score = 100.0; penalty = (100.0 / max(1, len(seq_names)))
        per_letter_t0 = 0.0
        waiting_start_l3 = timed_mode and (not bool(lv3_ready_flag_abc2))
        finished_and_saved = False

        j_phase = 0; j_hold_t0 = 0.0; j_vote_buf = deque(maxlen=WIN_VOTES)
        j_jo_done = False; j_ta_done = False

        abc2_state.update({
            "level": _level, "idx": 0, "total": len(seq_names),
            "current": (seq_names[0] if seq_names else ""),
            "level_done": False, "show_refs": show_refs,
            "waiting_ready": waiting_start_l3,
            "left": (L3_PER_LETTER_SEC if timed_mode else None),
            "score": (float(score) if timed_mode else None),
        })

    seq_names=[]; seq_idxs=[]
    show_refs=True; timed_mode=False
    i_curr=0; vote_buf=deque(maxlen=WIN_VOTES)
    holding=False; hold_t0=0.0; done=False
    score=100.0; penalty=0.0; per_letter_t0=0.0
    waiting_start_l3=False; finished_and_saved=False
    j_phase=0; j_hold_t0=0.0; j_vote_buf=deque(maxlen=WIN_VOTES)
    j_jo_done=False; j_ta_done=False

    configure_level()

    cap = cv.VideoCapture(0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv.flip(frame, 1)
            debug = frame.copy()
            h, w = debug.shape[:2]

            try:
                new_level = int(abc2_level)
            except Exception:
                new_level = _level
            if new_level != _level:
                _level = new_level
                configure_level()
                cv.putText(debug, f"Cambiado a nivel {_level}", (10, h-20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            header(debug, w, _level)
            progress(debug, i_curr, len(seq_names))

            # terminado
            if done:
                msg = ("Nivel completado. Pulsa 'Siguiente nivel'."
                       if _level in (1,2) else f"Examen terminado. Puntaje: {round(score,1)}")
                (tw, th), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                cv.putText(debug, msg, ((w - tw)//2, h//2),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
                if _level == 3 and not finished_and_saved:
                    finished_and_saved = True
                    u = session.get('usuario') or {}
                    uid = u.get('id', None)
                    ok_s, err = _guardar_abc2(score, usuario_id=uid)
                    cv.putText(debug,
                               "Resultados guardados ✓" if ok_s else f"No se pudo guardar: {err}",
                               (10, h-20),
                               cv.FONT_HERSHEY_SIMPLEX, 0.6,
                               (0,255,0) if ok_s else (0,0,255), 2)
                abc2_state.update({
                    "level": _level, "idx": len(seq_names), "total": len(seq_names),
                    "current": "", "level_done": True, "show_refs": show_refs,
                    "waiting_ready": False, "left": 0.0 if _level==3 else None,
                    "score": float(score) if _level==3 else None,
                })
                _, buf = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                continue

            # esperar “¿Listo?” en L3
            if waiting_start_l3:
                cv.putText(debug, "DIFÍCIL: Pulsa '¿Listo?' en la página.",
                           (10, 135), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)
                abc2_state.update({
                    "level": _level, "idx": i_curr, "total": len(seq_names),
                    "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                    "level_done": False, "show_refs": show_refs,
                    "waiting_ready": True, "left": L3_PER_LETTER_SEC, "score": float(score),
                })
                _, buf = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                waiting_start_l3 = not bool(lv3_ready_flag_abc2)
                if not waiting_start_l3:
                    per_letter_t0 = time.time()
                continue

            if i_curr >= len(seq_names):
                done = True
                continue

            objetivo = seq_names[i_curr]
            objetivo_lower = objetivo.lower()

            # mediapipe
            image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            image.flags.writeable = True

            # caso especial: J (JO -> TA)
            if objetivo_lower == 'j' and HAS_JO_TA:
                target(debug, objetivo, j_jo_done, j_ta_done)
                if results and results.multi_hand_landmarks:
                    hl = largest_hand(results.multi_hand_landmarks, w, h)
                    brect = calc_bounding_rect(debug, hl)
                    lm = calc_landmark_list(debug, hl)
                    feats = pre_process_landmark(lm)
                    debug = draw_landmarks(debug, lm)
                    cid, letra = predict_label(feats, labels_norm)
                    if cid in (JO_IDX, TA_IDX):
                        cv.putText(debug, (letra or '').upper(), (brect[0], brect[1]-10),
                                   cv.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,0), 2)
                        j_vote_buf.append(cid)
                if len(j_vote_buf) >= 3:
                    win_id, win_votes = Counter(j_vote_buf).most_common(1)[0]
                else:
                    win_id, win_votes = (-1, 0)

                now = time.time()
                if j_phase == 0:
                    if win_id == JO_IDX and win_votes >= VOTOS_MIN:
                        if j_hold_t0 == 0.0: j_hold_t0 = now
                        held = now - j_hold_t0
                        frac = min(1.0, held / HOLD_SEC)
                        cv.putText(debug, f"Sosteniendo JO: {held:0.1f}s", (10,165),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.85, (40,220,40), 2)
                        cv.rectangle(debug, (10,175), (10+int(300*frac),195), (40,220,40), -1)
                        cv.rectangle(debug, (10,175), (310,195), (100,100,100), 1)
                        if held >= HOLD_SEC:
                            j_jo_done = True; j_phase = 1; j_hold_t0 = 0.0; j_vote_buf.clear()
                    else:
                        j_hold_t0 = 0.0
                elif j_phase == 1:
                    if win_id == TA_IDX and win_votes >= VOTOS_MIN:
                        if j_hold_t0 == 0.0: j_hold_t0 = now
                        held = now - j_hold_t0
                        frac = min(1.0, held / HOLD_SEC)
                        cv.putText(debug, f"Sosteniendo TA: {held:0.1f}s", (10,165),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.85, (40,220,40), 2)
                        cv.rectangle(debug, (10,175), (10+int(300*frac),195), (40,220,40), -1)
                        cv.rectangle(debug, (10,175), (310,195), (100,100,100), 1)
                        if held >= HOLD_SEC:
                            j_ta_done = True
                            i_curr += 1
                            j_phase = 0; j_hold_t0 = 0.0; j_vote_buf.clear()
                            if timed_mode: per_letter_t0 = time.time()
                    else:
                        j_hold_t0 = 0.0

                left_val = None
                if timed_mode:
                    if per_letter_t0 == 0.0: per_letter_t0 = time.time()
                    elapsed = now - per_letter_t0
                    left = max(0.0, L3_PER_LETTER_SEC - elapsed)
                    left_val = left
                    cv.putText(debug, f"Tiempo: {left:0.1f}s", (10,135),
                               cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)
                    if left <= 0.0:
                        score = max(0.0, score - penalty)
                        i_curr += 1
                        j_phase = 0; j_hold_t0 = 0.0; j_vote_buf.clear()
                        j_jo_done = False; j_ta_done = False
                        per_letter_t0 = time.time()

                abc2_state.update({
                    "level": _level, "idx": i_curr, "total": len(seq_names),
                    "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                    "level_done": (i_curr >= len(seq_names)), "show_refs": show_refs,
                    "waiting_ready": False, "left": (float(left_val) if timed_mode else None),
                    "score": (float(score) if timed_mode else None),
                })
                _, buf = cv.imencode('.jpg', debug)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                continue

            # ruta estándar
            objetivo_idx = name_to_idx_valid.get(objetivo_lower, -1)
            target(debug, objetivo)

            winner_id = -1; winner_votes = 0; pred_txt = ""
            if results and results.multi_hand_landmarks:
                hl = largest_hand(results.multi_hand_landmarks, w, h)
                brect = calc_bounding_rect(debug, hl)
                lm = calc_landmark_list(debug, hl)
                feats = pre_process_landmark(lm)
                debug = draw_landmarks(debug, lm)
                cid, letra = predict_label(feats, labels_norm)
                if (letra is not None) and (cid in valid_idxs):
                    pred_txt = (letra or '').strip().upper()
                    cv.putText(debug, pred_txt, (brect[0], brect[1]-10),
                               cv.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,0), 2)
                    vote_buf.append(cid)
                if len(vote_buf) >= 3:
                    winner_id, winner_votes = Counter(vote_buf).most_common(1)[0]

            now = time.time()
            correct_now = (winner_id == objetivo_idx and winner_votes >= VOTOS_MIN)

            if correct_now:
                if not holding: holding = True; hold_t0 = now
                held = now - hold_t0
            else:
                holding = False; held = 0.0

            if holding:
                frac = min(1.0, held / HOLD_SEC)
                cv.putText(debug, f"Sosteniendo: {held:0.1f}s", (10,165),
                           cv.FONT_HERSHEY_SIMPLEX, 0.85, (40,220,40), 2)
                cv.rectangle(debug, (10,175), (10+int(300*frac),195), (40,220,40), -1)
                cv.rectangle(debug, (10,175), (310,195), (100,100,100), 1)
            else:
                if pred_txt:
                    cv.putText(debug, f"No coincide: {pred_txt}", (10,165),
                               cv.FONT_HERSHEY_SIMPLEX, 0.85, (0,0,255), 2)

            left_val = None
            if timed_mode:
                if per_letter_t0 == 0.0: per_letter_t0 = time.time()
                elapsed = now - per_letter_t0
                left = max(0.0, L3_PER_LETTER_SEC - elapsed)
                left_val = left
                cv.putText(debug, f"Tiempo: {left:0.1f}s", (10,135),
                           cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,215,255), 2)
                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0; per_letter_t0 = time.time()
                elif elapsed >= L3_PER_LETTER_SEC:
                    score = max(0.0, score - penalty)
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0; per_letter_t0 = time.time()
            else:
                if holding and (now - hold_t0) >= HOLD_SEC:
                    i_curr += 1; vote_buf.clear(); holding=False; hold_t0=0.0

            abc2_state.update({
                "level": _level, "idx": i_curr, "total": len(seq_names),
                "current": seq_names[i_curr] if i_curr < len(seq_names) else "",
                "level_done": (i_curr >= len(seq_names)), "show_refs": show_refs,
                "waiting_ready": False, "left": (float(left_val) if timed_mode else None),
                "score": (float(score) if timed_mode else None),
            })

            _, buf = cv.imencode('.jpg', debug)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
    finally:
        try: cap.release()
        except: pass

# ---------- Rutas ABC2 (idénticas a las que ya usas) ----------
@abc2_bp.route('/abc2')
@login_required_abc2
@role_required_abc2('estudiante')
def pagina_abc2():
    return render_template('abc2.html')

@abc2_bp.route('/video_abc2')
@login_required_abc2
@role_required_abc2('estudiante')
def video_abc2():
    return Response(gen_frames_abc2(), mimetype='multipart/x-mixed-replace; boundary=frame')

@abc2_bp.route('/abc2/next_level', methods=['POST'])
@login_required_abc2
@role_required_abc2('estudiante')
def abc2_next_level():
    global abc2_level
    abc2_level = 1 if abc2_level >= 3 else (abc2_level + 1)
    return ('', 204)

@abc2_bp.route('/abc2/ready', methods=['POST'])
@login_required_abc2
@role_required_abc2('estudiante')
def abc2_ready():
    global lv3_ready_flag_abc2
    lv3_ready_flag_abc2 = True
    return ('', 204)

@abc2_bp.route('/estado_letra_abc2')
@login_required_abc2
def estado_letra_abc2():
    default = {
        "level": int(abc2_level), "idx": 0, "total": 0, "current": "",
        "level_done": False, "show_refs": True, "waiting_ready": False,
        "left": None, "score": None
    }
    st = dict(default); st.update(abc2_state or {})
    # ← NUEVO: base pública para refs
    base_refs = url_for('static', filename='imagenes_abc2/')
    st["refs_base"] = base_refs[:-1] if base_refs.endswith('/') else base_refs
    return jsonify(st)


# ---------- CRUD ABC2 ----------
@abc2_bp.route('/abc2/list')
@login_required_abc2
@role_required_abc2('docente','estudiante')
def abc2_list():
    conn = get_connection()
    with conn.cursor() as c:
        c.execute("""
            SELECT id, nombre, apellido, puntaje, fecha
            FROM registros_abc2
            ORDER BY fecha DESC
        """)
        rows = c.fetchall()
        cols = [d[0] for d in (c.description or [])]
    if rows and not isinstance(rows[0], dict):
        registros = [dict(zip(cols, r)) for r in rows]
    else:
        registros = rows or []
    return render_template('crud_abc2_list.html', registros=registros)

@abc2_bp.route('/abc2/new', methods=['GET','POST'])
@login_required_abc2
@role_required_abc2('docente')
def abc2_new():
    if request.method == 'POST':
        nombre = (request.form.get('nombre') or '').strip()
        apellido = (request.form.get('apellido') or '').strip()
        puntaje = int(request.form.get('puntaje') or 0)
        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""
                INSERT INTO registros_abc2 (nombre, apellido, puntaje)
                VALUES (%s, %s, %s)
            """, (nombre, apellido, puntaje))
            conn.commit()
        return redirect(url_for('abc2.abc2_list'))
    return render_template('crud_abc2_form.html', registro=None)

@abc2_bp.route('/abc2/<int:rid>/edit', methods=['GET','POST'])
@login_required_abc2
@role_required_abc2('docente')
def abc2_edit(rid):
    if request.method == 'POST':
        nombre = (request.form.get('nombre') or '').strip()
        apellido = (request.form.get('apellido') or '').strip()
        puntaje = int(request.form.get('puntaje') or 0)
        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""
                UPDATE registros_abc2
                SET nombre=%s, apellido=%s, puntaje=%s
                WHERE id=%s
            """, (nombre, apellido, puntaje, rid))
            conn.commit()
        return redirect(url_for('abc2.abc2_list'))

    conn = get_connection()
    with conn.cursor() as c:
        c.execute("SELECT * FROM registros_abc2 WHERE id=%s", (rid,))
        reg = c.fetchone()
        if reg and not isinstance(reg, dict):
            cols = [d[0] for d in (c.description or [])]
            reg = dict(zip(cols, reg))
    return render_template('crud_abc2_form.html', registro=reg)

@abc2_bp.route('/abc2/<int:rid>/delete', methods=['POST'])
@login_required_abc2
@role_required_abc2('docente')
def abc2_delete(rid):
    conn = get_connection()
    with conn.cursor() as c:
        c.execute("DELETE FROM registros_abc2 WHERE id=%s", (rid,))
        conn.commit()
    return redirect(url_for('abc2.abc2_list'))

# Guardado vía fetch en L3 (si lo usas)
@abc2_bp.route('/abc2/guardar', methods=['POST'])
@login_required_abc2
@role_required_abc2('estudiante')
def abc2_guardar():
    data = request.get_json(silent=True) or {}
    score = data.get('score', None)
    if score is None:
        return ("Falta 'score'.", 400)
    u = session.get('usuario') or {}
    uid = u.get('id', None)
    nom = (u.get('nombre') or '').strip()
    ape = (u.get('apellido') or '').strip()
    try:
        conn = get_connection()
        with conn.cursor() as c:
            c.execute("""
                INSERT INTO registros_abc2 (usuario_id, nombre, apellido, puntaje, fecha)
                VALUES (%s, %s, %s, %s, NOW())
            """, (uid, nom, ape, int(round(float(score)))))
            conn.commit()
        return ('', 204)
    except Exception as e:
        return (f"No se pudo guardar: {e}", 500)

# ====== EXPORTAR ABC2 A EXCEL (estilizado) ======
from io import BytesIO

@abc2_bp.route('/abc2/export/xlsx', methods=['GET', 'POST'])
@login_required_abc2
@role_required_abc2('docente')  # agrega 'estudiante' si quieres permitirles exportar
def abc2_export_xlsx():
    """
    Exporta a Excel:
      - GET  => todas las filas
      - POST => espera JSON {"ids": [1,2,3,...]} para exportar solo visibles
    """
    # 1) Leer ids (si enviaron visibles por POST)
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
        base_sql = """
            SELECT id, nombre, apellido, puntaje, fecha
            FROM registros_abc2
        """
        if ids:
            ph = ",".join(["%s"] * len(ids))
            sql = f"{base_sql} WHERE id IN ({ph}) ORDER BY fecha DESC"
            c.execute(sql, ids)
        else:
            sql = f"{base_sql} ORDER BY fecha DESC"
            c.execute(sql)
        rows = c.fetchall() or []

    # 3) Construir Excel estilizado (openpyxl). Si falla, cae a CSV.
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.worksheet.table import Table, TableStyleInfo
        from openpyxl.formatting.rule import DataBarRule
        from openpyxl.utils import get_column_letter
        from datetime import datetime, date

        cols = ['ID', 'Nombre', 'Apellido', 'Puntaje', 'Fecha']

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Registros ABC2"

        # ---- Encabezado con estilo ----
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill("solid", fgColor="2563EB")  # azul 600
        align_center = Alignment(horizontal="center", vertical="center")
        thin = Side(style="thin", color="D9E1F2")
        border_all = Border(left=thin, right=thin, top=thin, bottom=thin)

        for j, h in enumerate(cols, start=1):
            cell = ws.cell(row=1, column=j, value=h)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = align_center
            cell.border = border_all

        # ---- Filas ----
        for i, r in enumerate(rows, start=2):
            # dict vs tupla
            if isinstance(r, dict):
                rid = r.get('id'); nom = r.get('nombre'); ape = r.get('apellido')
                punt = r.get('puntaje'); fec = r.get('fecha')
            else:
                rid, nom, ape, punt, fec = r

            ws.cell(row=i, column=1, value=rid).alignment = align_center
            ws.cell(row=i, column=2, value=nom)
            ws.cell(row=i, column=3, value=ape)

            c_p = ws.cell(row=i, column=4, value=punt)
            c_p.alignment = align_center
            c_p.number_format = "0"  # entero 0..100

            c_f = ws.cell(row=i, column=5, value=fec)
            if isinstance(fec, datetime):
                c_f.number_format = "yyyy-mm-dd hh:mm"
            elif isinstance(fec, date):
                c_f.number_format = "yyyy-mm-dd"
            c_f.alignment = align_center

            # bordes de la fila
            for j in range(1, 6):
                ws.cell(row=i, column=j).border = border_all

        # ---- Anchos ----
        widths = {1:10, 2:18, 3:18, 4:12, 5:20}
        for col_idx, w in widths.items():
            ws.column_dimensions[get_column_letter(col_idx)].width = w

        # ---- Tabla con rayado + autofiltro ----
        last_row = ws.max_row
        last_col = ws.max_column
        ref = f"A1:{get_column_letter(last_col)}{last_row}"
        table = Table(displayName="TablaABC2", ref=ref)
        table.tableStyleInfo = TableStyleInfo(
            name="TableStyleMedium9",
            showFirstColumn=False, showLastColumn=False,
            showRowStripes=True, showColumnStripes=False
        )
        ws.add_table(table)
        ws.auto_filter.ref = ref

        # ---- Congelar encabezado ----
        ws.freeze_panes = "A2"

        # ---- Data bars en Puntaje (col D) ----
        if last_row >= 2:
            col = 4
            rng = f"{get_column_letter(col)}2:{get_column_letter(col)}{last_row}"
            rule = DataBarRule(start_type="num", start_value=0,
                               end_type="num", end_value=100, showValue=True)
            ws.conditional_formatting.add(rng, rule)

        # ---- Config de página ----
        ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0

        # ---- Entregar archivo ----
        bio = BytesIO()
        wb.save(bio); bio.seek(0)
        filename = f"ABC2_registros_{time.strftime('%Y%m%d_%H%M%S')}.xlsx"
        return Response(
            bio.getvalue(),
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            headers={'Content-Disposition': f'attachment; filename={filename}'}
        )

    except Exception:
        # Fallback CSV con BOM (Excel-friendly)
        import io, csv as _csv
        sio = io.StringIO()
        w = _csv.writer(sio)
        w.writerow(['ID','Nombre','Apellido','Puntaje','Fecha'])
        for r in rows:
            if isinstance(r, dict):
                w.writerow([r.get('id'), r.get('nombre'), r.get('apellido'),
                            r.get('puntaje'), r.get('fecha')])
            else:
                w.writerow(list(r))
        data = sio.getvalue().encode('utf-8-sig')
        filename = f"ABC2_registros_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        return Response(
            data,
            mimetype='text/csv; charset=utf-8',
            headers={'Content-Disposition': f'attachment; filename={filename}'}
        )
