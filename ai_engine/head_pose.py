
import cv2
import numpy as np


class HeadPoseEstimator:

    def __init__(self, threshold=0.18):
        self.threshold = threshold

    def estimate(self, face):

    
        eye1 = np.array(face[4:6], dtype=float)
        eye2 = np.array(face[6:8], dtype=float)
        nose = np.array(face[8:10], dtype=float)

        
        if eye1[0] > eye2[0]:
            eye1, eye2 = eye2, eye1

        eye_center = (eye1 + eye2) / 2

        
        eye_axis = eye2 - eye1
        eye_distance = np.linalg.norm(eye_axis)

        
        if eye_distance < 20:
            return "Unknown", None

        
        score = np.dot(
            nose - eye_center,
            eye_axis
        ) / (eye_distance ** 2)

        
        if score < -self.threshold:
            orientation = "Looking Right"

        elif score > self.threshold:
            orientation = "Looking Left"

        else:
            orientation = "Forward"

        return orientation, float(score)

    def draw_orientation(self, frame, face, orientation):

        x, y, w, h = map(int, face[:4])

        if orientation == "Forward":
            color = (0, 255, 0)

        elif orientation == "Unknown":
            color = (200, 200, 200)

        else:
            color = (0, 165, 255)

        cv2.putText(
            frame,
            orientation,
            (x, min(y + h + 22, frame.shape[0] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        return frame
