

import cv2
import time

from ai_engine.camera import Camera
from ai_engine.face_detection import FaceDetector
from ai_engine.head_pose import HeadPoseEstimator


def main():

   
    camera = Camera(0)
    detector = FaceDetector()
    pose_estimator = HeadPoseEstimator()

    previous_time = time.perf_counter()
    fps = 0.0

    try:

        while True:

           
            frame = camera.get_frame()

            if frame is None:
                break

            
            faces = detector.detect(frame)

            
            frame = detector.draw_faces(frame, faces)

            
            forward_count = 0
            side_count = 0
            unknown_count = 0

           
            for face in faces:

                orientation, score = pose_estimator.estimate(face)

                frame = pose_estimator.draw_orientation(
                    frame,
                    face,
                    orientation
                )

                if orientation == "Forward":
                    forward_count += 1

                elif orientation == "Unknown":
                    unknown_count += 1

                else:
                    side_count += 1

            total_faces = len(faces)

            
            valid_faces = forward_count + side_count

            if valid_faces > 0:
                forward_percentage = (
                    forward_count / valid_faces
                ) * 100

                percentage_text = f"{forward_percentage:.1f}%"

            else:
                percentage_text = "N/A"

           
            current_time = time.perf_counter()
            elapsed = current_time - previous_time

            if elapsed > 0:
                fps = 0.9 * fps + 0.1 / elapsed

            previous_time = current_time

            
            cv2.rectangle(
                frame,
                (0, 0),
                (330, 175),
                (0, 0, 0),
                -1
            )

            statistics = [
                ("Smart Classroom AI", (255, 255, 255)),
                (f"Visible Faces: {total_faces}", (255, 255, 255)),
                (f"Forward: {forward_count}", (0, 255, 0)),
                (f"Sideways: {side_count}", (0, 165, 255)),
                (f"Unknown: {unknown_count}", (200, 200, 200)),
                (f"Forward-facing: {percentage_text}", (255, 255, 0)),
                (f"FPS: {fps:.1f}", (0, 255, 255))
            ]

            for i, (label, color) in enumerate(statistics):

                cv2.putText(
                    frame,
                    label,
                    (10, 20 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

           
            cv2.imshow("Smart Classroom Monitoring", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
