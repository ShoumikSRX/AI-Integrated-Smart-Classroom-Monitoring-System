
from flask import Flask, render_template, Response, jsonify
import cv2
import time
import threading

from ai_engine.camera import Camera
from ai_engine.face_detection import FaceDetector
from ai_engine.head_pose import HeadPoseEstimator
from ai_engine.face_recognition import FaceRecognizer
from ai_engine.student_store import load_students
from ai_engine.identity_matching import identify_student

app = Flask(__name__)


latest_frame = None

stats = {
    "faces": 0,
    "forward": 0,
    "sideways": 0,
    "unknown": 0,
    "percentage": None,
    "fps": 0,
    "status": "Starting"
}

lock = threading.Lock()
stop_event = threading.Event()



def ai_worker():

    global latest_frame, stats

    camera = None

    try:

        camera = Camera(0)
        detector = FaceDetector()
        pose_estimator = HeadPoseEstimator()
        recognizer = FaceRecognizer(threshold=0.5)
        students = load_students()

        print("Registered students:", len(students))

        previous_time = time.perf_counter()
        fps = 0.0

        while not stop_event.is_set():

            frame = camera.get_frame()

            if frame is None:
                raise RuntimeError("Camera frame unavailable")

           
            faces = detector.detect(frame)

           
            raw_frame = frame.copy()

            frame = detector.draw_faces(frame, faces)

            forward = 0
            sideways = 0
            unknown = 0

           
            
            for face in faces:

                # HEAD ORIENTATION ESTIMATION

                orientation, score = pose_estimator.estimate(face)

                frame = pose_estimator.draw_orientation(
                    frame,
                    face,
                    orientation
                )

                if orientation == "Forward":
                    forward += 1

                elif orientation == "Unknown":
                    unknown += 1

                else:
                    sideways += 1

                # STUDENT FACE RECOGNITION

                student = None

                x, y, w, h = map(int, face[:4])

                if min(w, h) >= 80:

                    try:

                        embedding = recognizer.extract_embedding(
                            raw_frame,
                            face
                        )

                        student, similarity = identify_student(
                            embedding,
                            students,
                            recognizer
                        )

                    except (cv2.error, ValueError):
                        student = None

                # DISPLAY STUDENT IDENTITY

                if student is not None:

                    name = student["name"]
                    roll_number = student["roll_number"]

                    label = f"{name} | {roll_number}"
                    color = (0, 255, 0)

                else:

                    label = "Unknown"
                    color = (0, 0, 255)

                cv2.putText(
                    frame,
                    label,
                    (max(0, x), max(15, y + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

           
            valid_faces = forward + sideways

            percentage = (
                round(forward / valid_faces * 100, 1)
                if valid_faces > 0 else None
            )

            
            current_time = time.perf_counter()
            elapsed = current_time - previous_time

            if elapsed > 0:
                fps = 0.9 * fps + 0.1 / elapsed

            previous_time = current_time

            
            success, buffer = cv2.imencode(".jpg", frame)

            if not success:
                continue

           
            with lock:

                latest_frame = buffer.tobytes()

                stats = {
                    "faces": len(faces),
                    "forward": forward,
                    "sideways": sideways,
                    "unknown": unknown,
                    "percentage": percentage,
                    "fps": round(fps, 1),
                    "status": "Online"
                }

    except Exception as error:

        print("AI Engine Error:", error)

    finally:

        if camera is not None:
            camera.release()

        with lock:
            latest_frame = None

            stats = {
                "faces": 0,
                "forward": 0,
                "sideways": 0,
                "unknown": 0,
                "percentage": None,
                "fps": 0,
                "status": "Offline"
            }



def generate_frames():

    while not stop_event.is_set():

        with lock:
            frame = latest_frame
            status = stats["status"]

        if status == "Offline":
            break

        if frame is None:
            time.sleep(0.05)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame
            + b"\r\n"
        )

        time.sleep(0.03)


@app.route("/")
def dashboard():

    return render_template("dashboard.html")

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/api/live")
def live_statistics():

    with lock:
        current_stats = stats.copy()

    return jsonify(current_stats)



if __name__ == "__main__":

    worker = threading.Thread(
        target=ai_worker,
        daemon=True
    )

    worker.start()

    try:

        app.run(
            host="127.0.0.1",
            port=5000,
            debug=False,
            threaded=True,
            use_reloader=False
        )

    finally:

        stop_event.set()
        worker.join(timeout=3)