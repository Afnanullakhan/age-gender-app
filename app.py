from flask import Flask, request, render_template, url_for
from tensorflow.keras.models import load_model
import cv2
import numpy as np
import os

app = Flask(__name__)

# ---------------------- Load Model ----------------------
# Load your existing trained model
# compile=False to avoid old loss/metric issues
model = load_model("age_gender_model.h5", compile=False)

# ---------------------- Upload Folder ----------------------
UPLOAD_FOLDER = "static"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ---------------------- Preprocess Image ----------------------
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # RGB channels
    img = cv2.resize(img, (128, 128))           # Input size used during training
    img = img / 255.0                            # Normalize if trained on 0-1
    img = np.expand_dims(img, axis=0)
    return img

# ---------------------- Routes ----------------------
@app.route('/')
def home():
    return render_template("upload.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400

    file = request.files['file']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Preprocess image
    img = preprocess_image(filepath)

    # Predict
    age_pred, gender_pred = model.predict(img)

    # ---------------------- Handle Age ----------------------
    # If age was normalized during training, multiply by 100
    predicted_age = int(age_pred[0][0] * 80)  # change *1 to *100 if normalized

    # ---------------------- Handle Gender ----------------------
    if gender_pred.shape[1] == 1:  # Sigmoid output
        predicted_gender = "Male" if gender_pred[0][0] < 0.3 else "Female"
    else:                          # Softmax output (2 units)
        predicted_gender = "Male" if np.argmax(gender_pred[0]) == 0 else "Female"

    return render_template(
        "result.html",
        age=predicted_age,
        gender=predicted_gender,
        image=file.filename
    )

# ---------------------- Run App ----------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))  # Render will set PORT automatically
    app.run(host="0.0.0.0", port=port, debug=True)
