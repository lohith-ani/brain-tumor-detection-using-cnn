from flask import Flask, render_template, request, jsonify, url_for
import os
from keras.models import load_model
from tensorflow import keras
import numpy as np
from PIL import Image
import re
from datetime import datetime
from groq import Groq
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# 3. Define groq_client globally (CRITICAL FIX)
if GROQ_API_KEY:
    groq_client = Groq(api_key=GROQ_API_KEY)
    print("✅ Groq Client initialized.")
else:
    groq_client = None
    print("⚠️ WARNING: Groq Client NOT initialized. Check your .env file.")

app = Flask(__name__)

# =========================
# Upload Folder
# =========================
UPLOAD_FOLDER = os.path.join('static', 'user_images')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# =========================
# Globals
# =========================
ims = 260
num_classes = 4

labels = {
    0: 'glioma_tumor',
    1: 'meningioma_tumor',
    2: 'no_tumor',
    3: 'pituitary_tumor'
}

# =========================
# Load Detection Model
# =========================
try:
    detection_model = load_model(os.path.join('models', 'Detector.h5'), compile=False)
    detection_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print("✅ Detection model loaded successfully.")
except Exception as e:
    print(f"❌ Detection model error: {e}")
    detection_model = None

# =========================
# Load Classification Model
# =========================
def create_classification_model():
    base_model = keras.applications.EfficientNetB2(
        weights="imagenet",
        input_shape=(ims, ims, 3),
        include_top=False,
    )
    x = inputs = keras.Input(shape=(ims, ims, 3))
    x = base_model(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.5)(x)
    outputs = keras.layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs)

try:
    classification_model = create_classification_model()
    classification_model.load_weights('./models/Classifier.h5')
    classification_model.build((None, ims, ims, 3))
    print("✅ Classification model loaded successfully.")
except Exception as e:
    print(f"❌ Classification model error: {e}")
    classification_model = None

# =========================
# Preprocessing
# =========================
def preprocess_for_detection(image):
    img = image.resize((224, 224)).convert('RGB')
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

def preprocess_for_classification(image):
    image = image.convert('RGB').resize((ims, ims))
    image_array = keras.preprocessing.image.img_to_array(image)
    return np.expand_dims(image_array, axis=0)

# =========================
# ✅ AI Explanation (EN + KN)
# =========================
def get_ai_explanation(tumor_type):
    try:
        prompt = f"""
Explain {tumor_type} in simple clean text.

Rules:
- No markdown (#, *)
- Proper paragraphs
- Easy to read

Return JSON:
{{
 "english": "text",
 "kannada": "text"
}}
"""

        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=1200
        )

        content = completion.choices[0].message.content

        # ✅ ADD THIS HERE
        import re
        content = re.sub(r"```.*?```", "", content, flags=re.DOTALL).strip()

        # Parse JSON
        import json
        try:
            parsed = json.loads(content)
            return parsed.get("english", ""), parsed.get("kannada", "")
        except:
            return content, content

    except Exception as e:
        print("Groq Error:", str(e))
        return "<p>Error loading</p>", "<p>ದೋಷ ಸಂಭವಿಸಿದೆ</p>"

# =========================
# Routes
# =========================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/detection", methods=['GET', 'POST'])
def detection():
    if request.method == 'POST':
        if detection_model is None:
            return render_template('detection.html', error="Model not loaded.")

        try:
            image = request.files.get('image')
            name = request.form.get('name')

            if not image or not name:
                return render_template('detection.html', error="Provide image and name.")

            name = re.sub(r'[^\w\-_. ]', '_', name)
            filename = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

            image.save(path)
            img = Image.open(path)

            prediction = detection_model.predict(preprocess_for_detection(img)).squeeze()
            has_tumor = prediction > 0.5

            return render_template(
                'detection.html',
                prediction="TUMOR DETECTED" if has_tumor else "NO TUMOR DETECTED",
                image_url=url_for('static', filename=f'user_images/{filename}'),
                has_tumor=has_tumor
            )

        except Exception as e:
            return render_template('detection.html', error=str(e))

    return render_template('detection.html')

# =========================
# Classification Page
# =========================
@app.route("/classification")
def classification():
    return render_template("classification.html")

# =========================
# Classify API
# =========================
@app.route("/classify", methods=['POST'])
def classify():
    if classification_model is None:
        return jsonify({'error': 'Model not loaded'})

    file = request.files.get('file')

    if not file or file.filename == '':
        return jsonify({'error': 'No file selected'})

    try:
        filename = f"classification_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        image = Image.open(filepath)

        preds = classification_model.predict(
            preprocess_for_classification(image)
        ).flatten()

        confidences = {
            labels[i]: float(preds[i])
            for i in range(num_classes)
        }

        sorted_preds = dict(
            sorted(confidences.items(), key=lambda x: x[1], reverse=True)
        )

        top_tumor = list(sorted_preds.keys())[0]

        # ✅ Get explanation
        english, kannada = get_ai_explanation(top_tumor)

        return jsonify({
            'predictions': sorted_preds,
            'english': english,
            'kannada': kannada,
            'image_url': url_for('static', filename=f'user_images/{filename}')
        })

    except Exception as e:
        print("❌ Classification Error:", str(e))
        return jsonify({'error': str(e)})

# =========================
# Run App
# =========================
if __name__ == "__main__":
    app.run(debug=True)