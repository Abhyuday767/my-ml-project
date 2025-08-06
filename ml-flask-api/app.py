from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

model = joblib.load("model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    try:
        # Load image using PIL
        image = Image.open(file).convert("L")  # Convert to grayscale
        image = image.resize((8, 8))  # Resize to 8x8

        # Convert image to numpy array
        image_array = np.array(image)

        # Normalize image to match training format
        image_array = 16 - (image_array / 16)  # Invert and scale
        image_array = image_array.flatten().reshape(1, -1)

        # Predict using the model
        prediction = model.predict(image_array)

        return jsonify({"prediction": int(prediction[0])})

    except Exception as e:
        print("Prediction error:", e)
        return jsonify({"error": "Prediction failed"}), 500

if __name__ == "__main__":
    app.run(port=5000)
