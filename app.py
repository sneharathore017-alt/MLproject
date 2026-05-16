from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import base64
from tensorflow.keras.models import load_model
import re

app = Flask(__name__)

# Load model once at startup
model = load_model("models/mnist_cnn.h5")
print("✅ Model loaded!")

def preprocess_image(img_data):
    # Decode base64 image
    img_data = re.sub('^data:image/.+;base64,', '', img_data)
    img_bytes = base64.b64decode(img_data)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)

    # Convert to grayscale
    if image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Skip blank canvas
    if gray.sum() < 1000:
        return None

    # --- Better preprocessing to avoid 0 vs 9 confusion ---

    # 1. Find the bounding box of the digit
    coords = cv2.findNonZero(gray)
    x, y, w, h = cv2.boundingRect(coords)

    # 2. Crop tightly around the digit
    cropped = gray[y:y+h, x:x+w]

    # 3. Add padding (20% of the larger dimension on each side)
    pad = int(max(w, h) * 0.25)
    cropped = cv2.copyMakeBorder(cropped, pad, pad, pad, pad,
                                  cv2.BORDER_CONSTANT, value=0)

    # 4. Resize to 20x20 (like MNIST preprocessing) then pad to 28x28
    resized = cv2.resize(cropped, (20, 20), interpolation=cv2.INTER_AREA)
    padded = np.pad(resized, ((4, 4), (4, 4)), 'constant', constant_values=0)

    # 5. Normalize
    normalized = padded.astype('float32') / 255.0

    # 6. Apply slight gaussian blur to smooth strokes
    normalized = cv2.GaussianBlur(normalized, (1, 1), 0)

    processed = normalized.reshape(1, 28, 28, 1)
    return processed, padded

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    img_data = data["image"]

    result = preprocess_image(img_data)

    if result is None:
        return jsonify({"digit": None, "confidence": 0, "probabilities": []})

    processed, preview = result

    # Predict
    prediction = model.predict(processed, verbose=0)
    digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    probabilities = [float(p) for p in prediction[0]]

    # If confidence is low, try inverted image too and pick best
    if confidence < 0.85:
        inverted = 1.0 - processed
        pred2 = model.predict(inverted, verbose=0)
        if float(np.max(pred2)) > confidence:
            prediction = pred2
            digit = int(np.argmax(pred2))
            confidence = float(np.max(pred2))
            probabilities = [float(p) for p in pred2[0]]

    return jsonify({
        "digit": digit,
        "confidence": round(confidence * 100, 1),
        "probabilities": probabilities
    })

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)