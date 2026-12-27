
import cv2
import numpy as np
from pathlib import Path


class FaceRecognizer:

    def __init__(self, threshold=0.5):

        self.threshold = threshold

        model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / "face_recognition_sface_2021dec.onnx"
        )

        if not model_path.exists():
            raise FileNotFoundError("SFace model not found")

        self.recognizer = cv2.FaceRecognizerSF.create(
            str(model_path),
            ""
        )

    def extract_embedding(self, frame, face):

        # Align and crop the detected face
        aligned_face = self.recognizer.alignCrop(
            frame,
            face
        )

        # Extract facial features
        embedding = self.recognizer.feature(
            aligned_face
        )

        # Convert into a one-dimensional vector
        embedding = embedding.flatten()

        # Normalize the embedding
        norm = np.linalg.norm(embedding)

        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid face embedding")

        embedding = embedding / norm

        return embedding

    def compare(self, embedding1, embedding2):

        # Calculate cosine similarity
        similarity = float(
            np.dot(embedding1, embedding2)
        )

        return similarity

    def is_match(self, embedding1, embedding2):

        similarity = self.compare(
            embedding1,
            embedding2
        )

        return similarity >= self.threshold, similarity 
