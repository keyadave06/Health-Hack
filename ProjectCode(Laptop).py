import cv2
from ultralytics import YOLO
import pyttsx3
import threading

model = YOLO('yolov8n.pt')

tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 150)
tts_engine.setProperty('volume', 0.9)

objects_to_announce = {
    'car': 1.5,
    'bus': 3.0,
    'person': 1.7,
    'stairs': 0.2,
    'pothole': 0.1,
    'speed bump': 0.15,
    'cell phone': 0.16,
}

FOCAL_LENGTH = 220

feed_laptopIP = "http://192.168.137.237:5000//video_feed"
cap = cv2.VideoCapture(feed_laptopIP)

if not cap.isOpened():
    print("Error: Could not open video stream")
    exit()

def announce_object(message):
    tts_thread = threading.Thread(target=speak, args=(message,))
    tts_thread.start()

def speak(message):
    tts_engine.say(message)
    tts_engine.runAndWait()

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame")
        break

    results = model(frame)
    frame_height, frame_width, _ = frame.shape
    
    path_left = frame_width / 3
    path_right = 2 * frame_width / 3

    for result in results:
        for obj in result.boxes:
            class_id = int(obj.cls)
            object_name = model.names[class_id]
            confidence = obj.conf.item()
            box = obj.xyxy[0]
            if object_name in objects_to_announce and confidence > 0.5:

                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2
                box_height = max(y2 - y1, 1)  

                real_height = objects_to_announce[object_name]
                distance = (FOCAL_LENGTH * real_height) / box_height
                distance = round(float(distance), 2)

                print(f"Object: {object_name}, Box Height (pixels): {box_height}, Estimated Distance: {distance} meters")

                
                if center_x <= path_left:
                    direction = "Move slightly to your right"
                elif center_x >= path_right:
                        direction = "Move slightly to your left"
                if path_left <= center_x <= path_right:
                        if center_x < frame_width / 2:
                            direction = "Move slightly to your right"
                        else:
                            direction = "Move slightly to your left"

                message = f"{object_name} detected at {distance} meters. {direction}."
                announce_object(message)

    annotated_frame = results[0].plot()
    cv2.imshow('Navigation Assist', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('f'):
        break
    
    frame_count+=1

cap.release()
cv2.destroyAllWindows()