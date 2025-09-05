#!/usr/bin/env python
# -*- coding: utf-8 -*-
import numpy as np
import tensorflow as tf

class PointHistoryClassifier(object):
    def __init__(
        self,
        model_path='model/point_history_classifier/point_history_classifier.tflite',
        score_th=0.0,            # ← umbral 0 si la salida es índice
        invalid_value=0,
        num_threads=1,
    ):
        self.interpreter = tf.lite.Interpreter(model_path=model_path,
                                               num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        # Debug (verás esto en consola al iniciar)
        try:
            print("PH input shape:", self.input_details[0].get('shape', None),
                  "output shape:", self.output_details[0].get('shape', None))
        except Exception:
            pass

        self.score_th = score_th
        self.invalid_value = invalid_value

    def __call__(self, point_history):
        # Asegura forma (1, 32)
        x = np.asarray(point_history, dtype=np.float32).reshape(1, -1)
        self.interpreter.set_tensor(self.input_details[0]['index'], x)
        self.interpreter.invoke()

        out = self.interpreter.get_tensor(self.output_details[0]['index'])
        out = np.array(out)

        # --- Caso 0-D: el modelo ya devuelve el índice como escalar ---
        if out.ndim == 0:
            return int(out.item())

        # --- Caso 1-D/2-D: puntuaciones ---
        if out.ndim == 1:
            scores = out
        elif out.ndim == 2:
            scores = out[0]
        else:
            scores = out.reshape(-1)

        if scores.size == 0:
            return self.invalid_value

        idx = int(np.argmax(scores))

        # Si usas puntuaciones y quieres umbral, súbelo (>0.0).
        if self.score_th and float(scores[idx]) < float(self.score_th):
            return self.invalid_value

        return idx
