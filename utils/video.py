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
from model import PointHistoryClassifier
from basededatos import get_connection
from utils.video import gen_frames

def gen_frames():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        debug_image = copy.deepcopy(frame)

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                processed = pre_process_landmark(landmark_list)
                class_id = classifier(processed)
                letra = labels[class_id]

                debug_image = draw_landmarks(debug_image, landmark_list)
                cv2.putText(debug_image, letra, (brect[0], brect[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        _, buffer = cv2.imencode('.jpg', debug_image)
        frame = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
