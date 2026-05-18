import cv2
import mediapipe as mp
import time

# Setup mediapipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Try camera index 1
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# If index 1 fails, try 0
if not cap.isOpened():
    cap = cv2.VideoCapture(1,cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
time.sleep(2)

while True:
    success, img = cap.read()

    if not success or img is None:
        print("Camera not found!")
        break

    # Flip like a mirror
    img = cv2.flip(img, 1)

    # Convert to RGB for mediapipe
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # Draw hand landmarks
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                img, handLms, mp_hands.HAND_CONNECTIONS
            )
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(img, (cx, cy), 8, (255, 0, 255), cv2.FILLED)

    # Show text on screen
    cv2.putText(img, "Hand Tracking - Press Q to quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2)

    cv2.imshow("Hand Tracking", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()