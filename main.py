import cv2
import mediapipe as mp
import os
import time
import numpy as np

# Parameters
width, height = 1280, 720
folderPath = "Presentations"

# Camera Setup
cap = cv2.VideoCapture(0)  # Gunakan 0 untuk default webcam
if not cap.isOpened():
    print("[ERROR] Cannot open camera. Please check the camera index or permissions.")
    exit(1)

cap.set(3, width)
cap.set(4, height)

# Mediapipe Hands setup with improved parameters
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,  # Dinamis untuk video
    max_num_hands=1,  # Fokus pada satu tangan untuk akurasi lebih baik
    min_detection_confidence=0.7,  # Meningkatkan dari 0.8 menjadi 0.7 untuk keseimbangan akurasi/stabilitas
    min_tracking_confidence=0.6,  # Meningkatkan dari 0.5 menjadi 0.6 untuk tracking lebih stabil
    model_complexity=1  # Tingkat kompleksitas model (0, 1, atau 2)
)
mpDraw = mp.solutions.drawing_utils
mpDrawStyles = mp.solutions.drawing_styles  # Tambahkan untuk visualisasi lebih baik

# Variables
delay = 20
buttonPressed = False
counter = 0
imgNumber = 0
annotations = [[]]
annotationNumber = -1
annotationStart = False
hs, ws = int(120 * 1), int(213 * 1)  # size of small image
last_finger_position = None  # Untuk smoothing posisi jari
gesture_stability_count = 0  # Membantu stabilitas deteksi gesture
current_gesture = None  # Gesture yang sedang terdeteksi

# Get list of presentation images
if not os.path.exists(folderPath):
    print(f"[ERROR] Folder '{folderPath}' does not exist.")
    exit(1)

pathImages = sorted(os.listdir(folderPath), key=len)
if not pathImages:
    print(f"[ERROR] No images found in folder: {folderPath}")
    exit(1)

print(pathImages)

# For FPS calculation
pTime = 0


# Fungsi untuk smoother finger detection
def smooth_position(current, previous, smoothing_factor=0.5):
    """Smoothing posisi finger dengan weighted average"""
    if previous is None:
        return current
    return (
        int(smoothing_factor * current[0] + (1 - smoothing_factor) * previous[0]),
        int(smoothing_factor * current[1] + (1 - smoothing_factor) * previous[1])
    )


# Fungsi untuk stabilisasi deteksi gesture
def detect_stable_gesture(fingers, prev_gesture, stability_count, required_stability=3):
    """Deteksi gesture yang stabil dengan memerlukan beberapa frame berturut-turut"""
    gesture_key = ''.join(map(str, fingers))  # Konversi gesture ke string untuk identifikasi

    if prev_gesture == gesture_key:
        stability_count += 1
    else:
        stability_count = 1
        prev_gesture = gesture_key

    if stability_count >= required_stability:
        return prev_gesture, stability_count, True

    return prev_gesture, stability_count, False


while True:
    success, img = cap.read()
    if not success:
        print("[ERROR] Failed to read from camera.")
        break

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    # Load current slide image
    if pathImages:  # Periksa apakah ada gambar
        pathFullImage = os.path.join(folderPath, pathImages[imgNumber])
        imgCurrent = cv2.imread(pathFullImage)
        if imgCurrent is None:
            print(f"[ERROR] Failed to load image: {pathFullImage}")
            # Coba gambar berikutnya jika ada
            if len(pathImages) > 1:
                imgNumber = (imgNumber + 1) % len(pathImages)
                continue
            else:
                break
    else:
        # Jika tidak ada gambar di folder, buat canvas kosong
        imgCurrent = np.zeros((height, width, 3), np.uint8)
        cv2.putText(imgCurrent, "No presentation images found!", (width // 4, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    indexFinger = None
    fingers = [0, 0, 0, 0, 0]
    is_stable_gesture = False

    if results.multi_hand_landmarks:
        handLms = results.multi_hand_landmarks[0]
        lmList = []

        # Gambarkan landmark tangan dengan style yang lebih baik
        mpDraw.draw_landmarks(
            img,
            handLms,
            mpHands.HAND_CONNECTIONS,
            mpDrawStyles.get_default_hand_landmarks_style(),
            mpDrawStyles.get_default_hand_connections_style()
        )

        for id, lm in enumerate(handLms.landmark):
            px, py = int(lm.x * width), int(lm.y * height)
            lmList.append((px, py))

        if lmList and len(lmList) >= 21:
            # Get raw index finger position
            raw_index_finger = lmList[8]

            # Apply smoothing to index finger position
            indexFinger = smooth_position(raw_index_finger, last_finger_position)
            last_finger_position = indexFinger

            # Determine fingers up
            # Thumb: different logic based on hand direction (works better)
            if lmList[4][0] < lmList[17][0]:  # If hand is facing right
                fingers[0] = 1 if lmList[4][0] < lmList[3][0] else 0
            else:  # If hand is facing left
                fingers[0] = 1 if lmList[4][0] > lmList[3][0] else 0

            # Rest of fingers: check if tip is above the second knuckle
            for i, (tip, pip) in enumerate([(8, 6), (12, 10), (16, 14), (20, 18)], start=1):
                # Check if finger tip is above finger pip (second joint)
                fingers[i] = 1 if lmList[tip][1] < lmList[pip][1] else 0

            # Stabilize the detected gesture
            current_gesture, gesture_stability_count, is_stable_gesture = detect_stable_gesture(
                fingers, current_gesture, gesture_stability_count
            )

            # Gestures - only respond to stable gestures
            if not buttonPressed and is_stable_gesture:
                if fingers == [1, 0, 0, 0, 0]:  # Thumb only
                    buttonPressed = True
                    if imgNumber > 0:
                        imgNumber -= 1
                        annotations = [[]]
                        annotationNumber = -1
                        annotationStart = False

                if fingers == [0, 0, 0, 0, 1]:  # Pinky only
                    buttonPressed = True
                    if imgNumber < len(pathImages) - 1:
                        imgNumber += 1
                        annotations = [[]]
                        annotationNumber = -1
                        annotationStart = False

                if fingers == [0, 1, 1, 0, 0] and indexFinger:  # Index + Middle (pointer)
                    cv2.circle(imgCurrent, indexFinger, 12, (0, 0, 255), cv2.FILLED)

                if fingers == [0, 1, 0, 0, 0] and indexFinger:  # Index only (drawing)
                    if not annotationStart:
                        annotationStart = True
                        annotationNumber += 1
                        annotations.append([])
                    annotations[annotationNumber].append(indexFinger)
                    cv2.circle(imgCurrent, indexFinger, 12, (0, 0, 255), cv2.FILLED)
                else:
                    annotationStart = False

                if fingers == [0, 1, 1, 1, 0]:  # Index + Middle + Ring (undo)
                    if annotations:
                        annotations.pop(-1)
                        annotationNumber -= 1 if annotationNumber > -1 else 0
                        buttonPressed = True

                if fingers == [1, 1, 1, 1, 1]:  # All fingers (clear)
                    annotations = [[]]
                    annotationNumber = -1
                    annotationStart = False
                    buttonPressed = True
    else:
        annotationStart = False
        last_finger_position = None
        current_gesture = None
        gesture_stability_count = 0

    if buttonPressed:
        counter += 1
        if counter > delay:
            counter = 0
            buttonPressed = False

    # Draw annotations with smoother lines
    for i, annotation in enumerate(annotations):
        if len(annotation) > 1:
            for j in range(1, len(annotation)):
                # Draw thicker line for better visibility
                cv2.line(imgCurrent, annotation[j - 1], annotation[j], (0, 0, 200), 8)

    # Add small camera image in top-right corner with border
    imgSmall = cv2.resize(img, (ws, hs))
    h, w, _ = imgCurrent.shape
    # Add white border around small image
    cv2.rectangle(imgCurrent, (w - ws - 2, 0 - 2), (w + 2, hs + 2), (255, 255, 255), 2)
    imgCurrent[0:hs, w - ws:w] = imgSmall

    # Display slide number
    cv2.putText(imgCurrent, f'Slide: {imgNumber + 1}/{len(pathImages)}', (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Calculate and display FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if cTime - pTime > 0 else 0
    pTime = cTime
    cv2.putText(imgCurrent, f'FPS: {int(fps)}', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (50, 255, 0), 2)

    # Show windows
    cv2.imshow("Slides", imgCurrent)
    cv2.imshow("Camera", img)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()