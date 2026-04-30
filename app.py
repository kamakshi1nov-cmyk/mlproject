from flask import Flask, render_template, request
import PyPDF2
import pickle
import re

app = Flask(__name__)

# ===============================
# Load Trained Model Files
# ===============================
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
encoder = pickle.load(open("label_encoder.pkl", "rb"))


# ===============================
# Extract Text from PDF Resume
# ===============================
def extract_text(file):
    text = ""
    reader = PyPDF2.PdfReader(file)

    for page in reader.pages:
        try:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
        except:
            pass

    return text


# ===============================
# Clean Resume Text
# ===============================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# ===============================
# Home Page
# ===============================
@app.route('/')
def home():
    return render_template("index.html")


# ===============================
# Upload Page
# ===============================
@app.route('/upload')
def upload():
    return render_template("upload.html")


# ===============================
# Predict Job Role
# ===============================
@app.route('/predict', methods=['POST'])
def predict():

    if 'resume' not in request.files:
        return "No file uploaded"

    file = request.files['resume']

    if file.filename == "":
        return "No selected file"

    if file:

        # Step 1: Extract PDF text
        text = extract_text(file)

        print("\n===== EXTRACTED RESUME TEXT =====\n")
        print(text[:1500])

        # Step 2: Clean text
        text = clean_text(text)

        # Step 3: Convert to vector
        text_vector = vectorizer.transform([text])

        # Step 4: Predict
        prediction = model.predict(text_vector)

        # Step 5: Decode Label
        result = encoder.inverse_transform(prediction)

        return render_template("result.html", prediction=result[0])

    return "Something went wrong"


# ===============================
# Run Flask App
# ===============================
if __name__ == "__main__":
    app.run(debug=True)