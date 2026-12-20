import cv2
import numpy as np
from ultralytics import YOLO
import pyttsx3
import threading
import queue

model = YOLO('yolov8n.pt')

tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 150)
tts_engine.setProperty('volume', 0.9)

speech_queue = queue.Queue()

def speech_worker():
    while True:
        message = speech_queue.get()
        if message == "STOP":
            break
        tts_engine.say(message)
        tts_engine.runAndWait()
        speech_queue.task_done()

speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()



def announce_object(message):
    speech_queue.put(message)

object_categories = {
    "person": {"type": "Person", "height": 1.7},
    "car": {"type": "Vehicle", "height": 1.5},
    "bus": {"type": "Vehicle", "height": 3.0},
    "bike": {"type": "Vehicle", "height": 1.2},
    "truck": {"type": "Vehicle", "height": 3.2},
    "stairs": {"type": "Obstacle", "height": 0.2},
    "pothole": {"type": "Obstacle", "height": 0.1},
    "speed bump": {"type": "Obstacle", "height": 0.15}
}

FOCAL_LENGTH = 220  

feed_laptopIP = "http://192.168.137.237:5000//video_feed"
cap = cv2.VideoCapture(feed_laptopIP)

if not cap.isOpened():
    print("Error: Could not open video stream")
    exit()

def detect_lanes(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    height, width = frame.shape[:2]
    mask = np.zeros_like(edges)
    region = np.array([
        [(50, height), (width - 50, height), (width // 2, height // 2)]
    ], np.int32)
    cv2.fillPoly(mask, region, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    return cv2.HoughLinesP(masked_edges, 1, np.pi/180, 50, minLineLength=100, maxLineGap=50)


def lane_detector():

    while True:
            lanes = detect_lanes(frame)
            if lanes is not None:
                for line in lanes:
                    x1, y1, x2, y2 = line[0]
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            else:
                announce_object("Warning! No lane detected, stay on footpath.")

lane_thread = threading.Thread(target=lane_detector, daemon= True)
lane_thread.start()


while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame")
        break

    frame = cv2.resize(frame, (640, 480))
    frame_height, frame_width = frame.shape[:2]

    path_left, path_right = frame_width / 3, 2 * frame_width / 3

    # lanes = detect_lanes(frame)
    # if lanes is not None:
    #     for line in lanes:
    #         x1, y1, x2, y2 = line[0]
    #         cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    # else:
    #     announce_object("Warning! No lane detected, stay on footpath.")

    results = model(frame)
    for result in results:
        for obj in result.boxes:
            class_id = int(obj.cls)
            object_name = model.names[class_id]
            confidence = obj.conf.item()

            if object_name in object_categories and confidence > 0.5:
                x1, y1, x2, y2 = map(int, obj.xyxy[0]) 
                center_x = (x1 + x2) / 2
                box_height = max(y2 - y1, 1)

                obj_type = object_categories[object_name]["type"]
                real_height = object_categories[object_name]["height"]
                distance = round((FOCAL_LENGTH * real_height) / box_height, 2)

                if path_left <= center_x <= path_right:
                    direction = "Move slightly to your right" if center_x < frame_width / 2 else "Move slightly to your left"
                    announce_object(f"{obj_type} detected at {distance} meters. {direction}.")
                else:
                    announce_object(f"{obj_type} detected at {distance} meters.")

                color = (0, 0, 255) if obj_type == "Obstacle" else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{obj_type} ({distance}m)", (x1, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow('Navigation Assist', frame)
    if cv2.waitKey(1) & 0xFF == ord('f'):
        break

cap.release()
cv2.destroyAllWindows()
speech_queue.put("STOP")
speech_thread.join()