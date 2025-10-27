import os
import io
import pickle
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- Initialize Flask App ---
app = Flask(__name__)
# Enable Cross-Origin Resource Sharing (CORS)
# This allows your frontend (running on a different address)
# to make requests to this backend.
CORS(app)

# --- Load Your Pre-trained Model ---
# IMPORTANT: Replace 'your_model.pkl' with the actual path to your model file.
# We load the model once when the server starts to save time on each request.
try:
    with open('your_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Error: Model file 'your_model.pkl' not found.")
    model = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- Helper Function: Preprocess Image ---
# IMPORTANT: You MUST customize this function.
# The steps here (resize, convert to array, normalize) must
# EXACTLY match the preprocessing steps you used to train your model.
def preprocess_image(image_file_storage):
    """
    Reads an image from Flask's file storage, preprocesses it,
    and prepares it for the model.
    """
    try:
        # Read image data from FileStorage object
        image_data = image_file_storage.read()
        # Open the image using PIL (Python Imaging Library)
        image = Image.open(io.BytesIO(image_data))

        # 1. Ensure image is in RGB format (if your model expects 3 channels)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # 2. Resize to the exact dimensions your model was trained on
        # Example: (224, 224) is common for many vision models
        target_size = (224, 224)
        image = image.resize(target_size)

        # 3. Convert image to a NumPy array
        image_array = np.array(image)

        # 4. Normalize the pixel values (e.g., scale to [0, 1])
        # This is a common step, but adjust if your model expects [-1, 1] or something else.
        image_array = image_array / 255.0

        # 5. Add a batch dimension (if your model expects it)
        # Most models expect (batch_size, height, width, channels)
        # So, (224, 224, 3) becomes (1, 224, 224, 3)
        image_array = np.expand_dims(image_array, axis=0)

        return image_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

# --- API Endpoint for Prediction ---
@app.route('/predict', methods=['POST'])
def predict():
    """
    Receives data from the frontend, processes it,
    makes a prediction, and returns the result.
    """
    if model is None:
        return jsonify({'error': 'Model is not loaded. Check server logs.'}), 500

    try:
        # --- 1. Get Text & Number Data ---
        # Data sent using FormData is in request.form
        name = request.form.get('name')
        age = float(request.form.get('age'))
        phone = request.form.get('phone')
        bp = float(request.form.get('bp'))
        sugar_level = float(request.form.get('sugar_level'))
        symptoms = request.form.get('symptoms')

        # --- 2. Get Image File ---
        if 'disease_picture' not in request.files:
            return jsonify({'error': 'No image file provided.'}), 400

        image_file = request.files['disease_picture']

        if image_file.filename == '':
            return jsonify({'error': 'No image file selected.'}), 400

        # --- 3. Preprocess the Image ---
        processed_image = preprocess_image(image_file)
        if processed_image is None:
            return jsonify({'error': 'Failed to process image.'}), 500

        # --- 4. Prepare Data for Model ---
        # CRITICAL: You must structure this 'model_input' to
        # exactly match the input your model.predict() function expects.
        #
        # This is just an EXAMPLE.
        # Maybe your model takes all inputs in a single list or array.
        # Maybe your image model is separate from your text/number model.
        #
        # Example: If your model takes one big array:
        # model_input = [age, bp, sugar_level, ... other features ...]
        # You'll also need to handle the 'symptoms' (e.g., one-hot encoding)
        # and the 'processed_image' separately.
        #
        # A more likely scenario for a mixed-data model:
        # model.predict([list_of_numerical_data, image_array, list_of_text_data])
        #
        # For this example, I'll assume the model takes the image
        # and a list of the other features.
        # This part requires you to know your model's input shape.

        # Example:
        # numerical_features = np.array([[age, bp, sugar_level]])
        # symptoms_features = ... (process symptoms text) ...
        #
        # This is the most important part to customize.
        # Let's assume your model predict function is as follows:
        # prediction = model.predict(image_input=processed_image, text_input=[symptoms], numerical_input=[[age, bp, sugar_level]])
        #
        # For simplicity, I'll pretend the model.predict() just wants the image
        # and a list of the other features.
        #
        # model_input_features = [age, bp, sugar_level] # Add processed symptoms here
        # prediction_output = model.predict([processed_image, model_input_features])
        
        # --- 5. Make Prediction ---
        # This is a placeholder. Replace with your actual model's predict call.
        # For example, if your model only predicts based on the image:
        prediction_output = model.predict(processed_image)

        # Assuming the model outputs the remedies directly
        # You might need to decode the output (e.g., from a number to a text label)
        remedies = str(prediction_output[0]) # Get the first prediction

        # --- 6. Send Response Back to Frontend ---
        # We return the result as JSON
        return jsonify({
            'message': 'Prediction successful',
            'patient_name': name,
            'remedies': remedies
        })

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': f'An error occurred: {e}'}), 500

# --- Run the App ---
if __name__ == '__main__':
    # 'debug=True' reloads the server on code changes
    # 'port=5000' is the standard for Flask dev servers
    app.run(debug=True, port=5000)
