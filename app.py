from flask import Flask, render_template, request, redirect, url_for
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load your models here (example)
age_model = load_model('models/age_model.h5')
gender_model = load_model('models/gender_model.h5')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return redirect(request.url)
    
    file = request.files['image']
    if file.filename == '':
        return redirect(request.url)
    
    # Convert image to array for prediction
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # Resize/normalize according to your model's requirement
    img_resized = cv2.resize(img, (224, 224))  # example size
    img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)
    
    # Predict age and gender
    age_pred = int(age_model.predict(img_resized)[0][0])
    gender_pred = "Male" if gender_model.predict(img_resized)[0][0] > 0.5 else "Female"
    
    return render_template('result.html', age=age_pred, gender=gender_pred)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))  # Use Render's PORT
    app.run(host='0.0.0.0', port=port)
