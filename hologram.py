import cv2
import numpy as np
import mediapipe as mp
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    running_mode=vision.RunningMode.IMAGE
)
detector = vision.HandLandmarker.create_from_options(options)

EFFECTS = ["glitch", "edges", "thermal", "night_vision", "invert", "none"]
effect_index = 0

def apply_effect(crop_img, effect_type):
    """Applies specific filter effect to the warped portal box"""
    if crop_img is None or crop_img.size == 0:
        return crop_img

    if effect_type == "invert":
        return cv2.bitwise_not(crop_img)

    elif effect_type == "edges":
        gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    elif effect_type == "thermal":
        gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    elif effect_type == "night_vision":
        green_img = crop_img.astype(np.float32)
        green_img[:, :, 0] *= 0.2  
        green_img[:, :, 1] = np.clip(green_img[:, :, 1] * 1.5 + 30, 0, 255)
        green_img[:, :, 2] *= 0.2 
        return green_img.astype(np.uint8)

    elif effect_type == "glitch":
        glitch_img = crop_img.copy()
        b, g, r = cv2.split(glitch_img)
        b = np.roll(b, 8, axis=1)
        r = np.roll(r, -8, axis=1)
        res = cv2.merge([b, g, r])
        res[::4, :, :] = 0
        return res

    return crop_img
    
pinch_threshold = 0.05
both_pinch_counter = 0
PINCH_HOLD_FRAMES = 5

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    if result.hand_landmarks and len(result.hand_landmarks) == 2:
        hand1 = result.hand_landmarks[0]
        hand2 = result.hand_landmarks[1]

        if hand1[0].x < hand2[0].x:
            left_hand, right_hand = hand1, hand2
        else:
            left_hand, right_hand = hand2, hand1

        left_size = math.hypot(left_hand[0].x - left_hand[9].x, left_hand[0].y - left_hand[9].y)
        right_size = math.hypot(right_hand[0].x - right_hand[9].x, right_hand[0].y - right_hand[9].y)
        
        left_size = max(left_size, 0.001)
        right_size = max(right_size, 0.001)

        d_left_raw = math.hypot(left_hand[4].x - left_hand[8].x, left_hand[4].y - left_hand[8].y)
        d_right_raw = math.hypot(right_hand[4].x - right_hand[8].x, right_hand[4].y - right_hand[8].y)

        d_left = d_left_raw / left_size
        d_right = d_right_raw / right_size

        if d_left < pinch_threshold and d_right < pinch_threshold:
            both_pinch_counter += 1
            if both_pinch_counter == PINCH_HOLD_FRAMES:
                effect_index = (effect_index + 1) % len(EFFECTS)
        else:
            both_pinch_counter = 0

        p1 = [int(left_hand[8].x * w), int(left_hand[8].y * h)]
        p2 = [int(right_hand[8].x * w), int(right_hand[8].y * h)]
        p3 = [int(right_hand[4].x * w), int(right_hand[4].y * h)]
        p4 = [int(left_hand[4].x * w), int(left_hand[4].y * h)]
        quad_pts = np.float32([p1, p2, p3, p4])

        box_w, box_h = 400, 200
        dst_pts = np.float32([[0, 0], [box_w, 0], [box_w, box_h], [0, box_h]])

        M = cv2.getPerspectiveTransform(quad_pts, dst_pts)
        warped = cv2.warpPerspective(frame, M, (box_w, box_h))

        filtered_warped = apply_effect(warped, EFFECTS[effect_index])

        M_inv = cv2.getPerspectiveTransform(dst_pts, quad_pts)
        unwarped = cv2.warpPerspective(filtered_warped, M_inv, (w, h))

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.int32(quad_pts), 255)
        frame = np.where(mask[:, :, None] == 255, unwarped, frame)

        cv2.polylines(frame, [np.int32(quad_pts)], True, (255, 255, 255), 2)

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            for landmark in hand:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 3, (120, 120, 255), -1)

    cv2.putText(frame, f"Effect: {EFFECTS[effect_index]}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Hologram Glitch Band", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('n'):  
        effect_index = (effect_index + 1) % len(EFFECTS)

cap.release()
cv2.destroyAllWindows()