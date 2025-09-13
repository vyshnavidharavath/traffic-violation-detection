import cv2
from ultralytics import YOLO

# Load YOLOv8 models
vehicle_model = YOLO("yolov8n.pt")        # detects car, bus, truck, person, motorcycle
helmet_model = YOLO("helmet.pt")          # custom helmet detection model

# Open webcam (0) or video
cap = cv2.VideoCapture("WhatsApp Video 2025-09-11 at 17.49.54_5c0f2d55.mp4")

# Define stop line (y position)
STOP_LINE = 300
SIGNAL_RED = True   # Assume sign is red for demo

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Vehicle + person detection
    results = vehicle_model(frame, stream=True)

    # Draw stop line
    cv2.line(frame, (0, STOP_LINE), (frame.shape[1], STOP_LINE), (0, 0, 255), 2)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = vehicle_model.names[cls]

            # Check only vehicles & motorcycles
            if label in ["car", "bus", "truck", "motorcycle"]:
                color = (0, 255, 0)
                violation = False

                # 🚦 Rule 1: Red light violation
                if SIGNAL_RED and y2 > STOP_LINE:
                    violation = True
                    color = (0, 0, 255)
                    cv2.putText(frame, "Red Light Violation!", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # 🪖 Rule 2: Helmet violation (for motorcycles only)
                if label == "motorcycle":
                    rider = frame[y1:y2, x1:x2]  # crop motorcycle region
                    helmet_results = helmet_model(rider, stream=True)

                    has_helmet = False
                    for hr in helmet_results:
                        for hbox in hr.boxes:
                            hcls = int(hbox.cls[0])
                            hlabel = helmet_model.names[hcls]
                            if hlabel == "helmet":
                                has_helmet = True

                    if not has_helmet:
                        violation = True
                        color = (0, 0, 255)
                        cv2.putText(frame, "No Helmet!", (x1, y2 + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Draw bounding box for vehicle
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Traffic Rule & Helmet Violation Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()