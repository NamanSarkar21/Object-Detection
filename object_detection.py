import torch
import pyttsx3
import cv2
import threading

# Load YOLOv5 model (YOLOv5s model is suitable for accuracy and speed on portable devices)
model = torch.hub.load('ultralytics/yolov5', 'yolov5n')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device).eval()
model.conf = 0.5
model.iou = 0.45
model.multi_scale = True
if device.type == 'cuda':
    model.half()

# Initialize Text-to-Speech (TTS) engine
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 150)  # Adjust the speech rate if necessary

# Start video capture
camera = cv2.VideoCapture(0)  # Use 0 for a webcam, or provide a video file path
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def speak(text):
    """Announce objects audibly."""
    tts_engine.say(text)
    tts_engine.runAndWait()

def detect_objects():
    global last_announcement_time, spoken_objects
    print("Starting real-time object detection...")
while True:
    ret, frame = camera.read()
    frame = cv2.resize(frame, (640, 480))  # Resize to 640x480 or smaller
    if not ret:
        print("Failed to capture frame. Exiting...")
        break

    frame_count = 0
    if frame_count % 2 == 0:  # Skip alternate frames

        # Perform object detection
        results = model(frame)

        # Preprocess
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        img = img.unsqueeze(0).to(device)
        if device.type == 'cuda':
            img = img.half()

    frame_count += 1

    # Extract detections (classes and coordinates)
    detections = results.xyxy[0].numpy()  # [x_min, y_min, x_max, y_max, confidence, class]

    for detection in detections:
        x_min, y_min, x_max, y_max, confidence, obj_class = detection
        class_name = model.names[int(obj_class)]  # Convert class index to label
        if confidence > 0.5:  # Adjust threshold as necessary
            # Annotate detected objects on the frame
            cv2.rectangle(frame, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)
            cv2.putText(frame, class_name, (int(x_min), int(y_min) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Announce detected objects
            threading.Thread(target=speak, args=(f"{class_name} ahead",)).start()

    # Display frame with annotations
    cv2.imshow('Real-Time Object Detection', frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break 

detection_thread = threading.Thread(target=detect_objects)
detection_thread.start()

# Release resources
camera.release()
cv2.destroyAllWindows()
