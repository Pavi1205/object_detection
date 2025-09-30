import cv2
from ultralytics import YOLO

# -----------------------
# Load YOLOv8 model
# -----------------------
model = YOLO("yolov8n.pt")  # small & fast for real-time detection

# -----------------------
# Video writer setup (to save video)
# -----------------------
frame_width, frame_height = 640, 480
out = cv2.VideoWriter(
    "output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    20,
    (frame_width, frame_height)
)

# -----------------------
# Start Camera
# -----------------------
cap = cv2.VideoCapture(0)
cap.set(3, frame_width)
cap.set(4, frame_height)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -----------------------
    # Run YOLO detection
    # -----------------------
    results = model(frame)

    # -----------------------
    # Annotated frame with bounding boxes
    # -----------------------
    annotated_frame = results[0].plot()

    # -----------------------
    # Count people (class 0 = person)
    # -----------------------
    num_people = sum([1 for r in results[0].boxes.cls if int(r) == 0])
    cv2.putText(annotated_frame, f"People: {num_people}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # -----------------------
    # Trigger event if phone detected (class 67 = cell phone)
    # -----------------------
    phone_detected = any(int(r) == 67 for r in results[0].boxes.cls)
    if phone_detected:
        cv2.putText(annotated_frame, "Phone Detected!", (10,70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # -----------------------
    # Show frame
    # -----------------------
    cv2.imshow("YOLOv8 Real-World Detection", annotated_frame)
    out.write(annotated_frame)

    key = cv2.waitKey(1)
    if key == 27:  # ESC to quit
        break
    elif key == ord("s"):  # Press 's' to save snapshot
        cv2.imwrite("snapshot.jpg", annotated_frame)

cap.release()
out.release()
cv2.destroyAllWindows()
