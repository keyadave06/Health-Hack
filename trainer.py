from ultralytics import YOLO

# Load a pre-trained YOLOv8 model
model = YOLO("yolov8n.pt")  # Use 'yolov8s.pt' for better accuracy

# Train the model on traffic signals


if __name__ == '__main__':

    model.train(data="data.yaml", epochs=50, imgsz=640, batch=8, lr0=0.001)