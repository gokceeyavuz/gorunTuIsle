import cv2
import os

def convert_avi_to_mp4(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"Error: Input file not found: {input_path}")
        return

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {input_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Input Video: {width}x{height} @ {fps}fps")

    # Use 'avc1' (H.264) for macOS compatibility
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not out.isOpened():
        print("Error: Could not create VideoWriter with 'avc1'. Trying 'mp4v'...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
    if not out.isOpened():
        print("Error: Could not create VideoWriter.")
        return

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        out.write(frame)
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Converted {frame_count} frames...")

    cap.release()
    out.release()
    print(f"Conversion complete: {output_path}")

if __name__ == "__main__":
    input_file = "professional_tank_detection_result.avi"
    output_file = "professional_tank_detection_result_final.mp4"
    convert_avi_to_mp4(input_file, output_file)
