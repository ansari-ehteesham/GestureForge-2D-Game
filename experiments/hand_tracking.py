import cv2
import mediapipe as mp
import time

# Configure the AI model
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize webcam
camera = cv2.VideoCapture(0)

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as model:
        start_time = time.monotonic_ns()
        last_timestamp = 0
        while True:
            success, frame = camera.read()

            if not success:
                print("Failed to capture frame")
                break

            # Mirror the webcam
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Convert into MediaPipe image format
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Run AI inference
            elapsed_ms = (time.monotonic_ns() - start_time) // 1_000_000

            timestamp = max(elapsed_ms, last_timestamp + 1)
            last_timestamp = timestamp

            result = model.detect_for_video(mp_image, timestamp)

            height, width, _ = frame.shape

            # Draw hand landmarks
            for hand in result.hand_landmarks:
                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            # Display detected hand count
            cv2.putText(
                frame,
                f"Hands: {len(result.hand_landmarks)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("GestureForge AI - Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()