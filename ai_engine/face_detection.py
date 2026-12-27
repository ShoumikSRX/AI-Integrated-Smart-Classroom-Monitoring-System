
import cv2
from pathlib import Path


class FaceDetector:

    def __init__(self, confidence=0.8):

        model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / "face_detection_yunet_2023mar.onnx"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        self.detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (640, 480),
            confidence,
            0.3,
            5000
        )

    def detect(self, frame):

        height, width = frame.shape[:2]

        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(frame)

        if faces is None:
            return []

        return faces

    def draw_faces(self, frame, faces):

        for face in faces:

            x, y, w, h = map(int, face[:4])

            confidence = float(face[14])

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            label = f"Face: {confidence * 100:.1f}%"

            cv2.putText(
                frame,
                label,
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            
            for i in range(5):

                px = int(face[4 + i * 2])
                py = int(face[5 + i * 2])

                cv2.circle(
                    frame,
                    (px, py),
                    3,
                    (0, 255, 255),
                    -1
                )

        return frame
