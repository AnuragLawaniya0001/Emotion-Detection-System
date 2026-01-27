from flask import Flask, render_template, request
import tensorflow as tf
import cv2
import numpy as np
import os
from PIL import Image


IMG_WIDTH = 48
IMG_HEIGHT = 48
UPLOAD_FOLDER = "static/uploads"

MODEL_PATH = r"C:\Users\Anurag Lawaniya\Desktop\updating projects\emotion\web-page\emotion_detection_model.keras"

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


facec = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ================= LOAD MODEL =================
model = tf.keras.models.load_model(MODEL_PATH)
print(" Model Loaded")


def prepare_image_for_prediction(face_img):
    img = cv2.resize(face_img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    return img


@app.route("/", methods=["GET", "POST"])
def index():
    emotion = None
    confidence = None
    image_path = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")

        if not file:
            error = "No image uploaded"
            return render_template("index.html", error=error)

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(file_path)
        image_path = file_path

        image = cv2.imread(file_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = facec.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            error = "No face detected"
            return render_template("index.html", image=image_path, error=error)

        x, y, w, h = faces[0]
        face_roi = gray[y:y+h, x:x+w]

        processed_img = prepare_image_for_prediction(face_roi)
        predictions = model.predict(processed_img, verbose=0)

        idx = np.argmax(predictions[0])
        emotion = emotion_labels[idx]
        confidence = round(predictions[0][idx] * 100, 2)

        cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(image, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        cv2.imwrite(file_path, image)

    return render_template(
        "index.html",
        image=image_path,
        emotion=emotion,
        confidence=confidence,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
