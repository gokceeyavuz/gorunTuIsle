from ultralytics import YOLO
import cv2

def debug_detections(video_path, model_path):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    
    print(f"DEBUGGING {video_path} with {model_path}")
    
    frame_count = 0
    while cap.isOpened() and frame_count < 60:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        results = model(frame, verbose=False)
        
        print(f"--- Frame {frame_count} ---")
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls]
                print(f"  Found: {label} (Class {cls}) Conf: {conf:.2f}")

    cap.release()

if __name__ == "__main__":
    debug_detections("logolu_test.mp4", "models/best.pt")
