
import cv2

from ai_engine.camera import Camera
from ai_engine.face_detection import FaceDetector
from ai_engine.face_recognition import FaceRecognizer


detector = FaceDetector()
recognizer = FaceRecognizer()
camera = Camera(0)

registered_embedding = None
registered_name = "Shoumik"

print("Face Recognition System Started")
print("Press S to register your face")
print("Press R to reset registration")
print("Press Q to exit")

try:

    while True:

        frame = camera.get_frame()

        if frame is None:
            break

        # Detect faces
        faces = detector.detect(frame)

        # Keep an unmodified frame for recognition
        display = detector.draw_faces(
            frame.copy(),
            faces
        )

        for face in faces:

            name = "Unknown"
            similarity = None

            x, y, w, h = map(int, face[:4])

            if registered_embedding is not None:

                # Generate current face embedding
                current_embedding = (
                    recognizer.extract_embedding(
                        frame,
                        face
                    )
                )

                matched, similarity = recognizer.is_match(
                    registered_embedding,
                    current_embedding
                )

                if matched:
                    name = registered_name

            # Select label color
            color = (
                (0, 255, 0)
                if name != "Unknown"
                else (0, 0, 255)
            )

            label = name

            if similarity is not None:
                label = f"{name} | {similarity:.2f}"

            cv2.putText(
                display,
                label,
                (max(0, x), min(y + h + 25,
                                display.shape[0] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        cv2.putText(
            display,
            "S: Register | R: Reset | Q: Exit",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Smart Classroom - Recognition", display)

        key = cv2.waitKey(1) & 0xFF

        # Register face
        if key == ord("s"):

            if len(faces) == 1:

                face = faces[0]

                if min(face[2], face[3]) >= 80:

                    registered_embedding = (
                        recognizer.extract_embedding(
                            frame,
                            face
                        )
                    )

                    print("Registration successful!")
                    print("Name:", registered_name)
                    print("Embedding shape:",
                          registered_embedding.shape)

                else:
                    print("Please move closer to the camera")

            else:
                print("Exactly one face must be visible")

        elif key == ord("r"):

            registered_embedding = None
            print("Registration cleared")

        elif key == ord("q"):

            break

finally:

    camera.release()
    cv2.destroyAllWindows()
