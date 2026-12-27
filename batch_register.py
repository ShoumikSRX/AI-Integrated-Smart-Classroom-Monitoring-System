
import cv2
from pathlib import Path

from ai_engine.face_detection import FaceDetector
from ai_engine.face_recognition import FaceRecognizer
from ai_engine.student_store import (
    register_student,
    load_students
)

DATASET_PATH = Path(__file__).resolve().parent / "Datasets"

MIN_SAMPLES = 4

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

def main():

    if not DATASET_PATH.exists():
        print("Dataset folder not found.")
        return

    consent = input(
        "Have all students consented to enrollment? (y/n): "
    ).strip().lower()

    if consent != "y":
        print("Batch enrollment cancelled.")
        return

    detector = FaceDetector()
    recognizer = FaceRecognizer()

    registered_ids = {
        student["roll_number"]
        for student in load_students()
    }

    for student_folder in sorted(DATASET_PATH.iterdir()):

        if not student_folder.is_dir():
            continue

        if "__" not in student_folder.name:
            print("Invalid folder:", student_folder.name)
            continue

        roll_number, name = student_folder.name.split(
            "__", 1
        )

        roll_number = roll_number.strip().upper()
        name = name.strip()

        if not roll_number or not name:
            continue

        if roll_number in registered_ids:
            print(f"{name} is already registered. Skipping.")
            continue

        embeddings = []

        print(f"\nProcessing: {name} ({roll_number})")

        for image_path in sorted(student_folder.iterdir()):

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                print("Cannot read:", image_path.name)
                continue

            faces = detector.detect(image)

            # Enrollment requires exactly one face
            if len(faces) != 1:
                print("Skipped:", image_path.name)
                continue

            face = faces[0]

            if min(face[2], face[3]) < 80:
                print("Face too small:", image_path.name)
                continue

            try:

                embedding = recognizer.extract_embedding(
                    image,
                    face
                )

                embeddings.append(embedding)

                print("Processed:", image_path.name)

            except (cv2.error, ValueError) as error:

                print("Invalid sample:", image_path.name)
                print(error)

        if len(embeddings) >= MIN_SAMPLES:

            register_student(
                roll_number,
                name,
                embeddings
            )

            registered_ids.add(roll_number)

            print(f"Successfully enrolled: {name}")
            print(f"Embeddings stored: {len(embeddings)}")

        else:

            print(
                f"Not enough valid samples for {name}: "
                f"{len(embeddings)}/{MIN_SAMPLES}"
            )

    print("\nBatch enrollment completed.")
    print("Total enrolled students:", len(load_students()))

if __name__ == "__main__":
    main()