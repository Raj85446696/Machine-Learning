import pickle
from flask import Flask, request, jsonify
from flask_cors import CORS  # NEW

app = Flask(__name__)
CORS(app)  # NEW → allow all origins

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    iq = float(data["iq"])
    cgpa = float(data["cgpa"])
    prediction = model.predict([[iq, cgpa]])[0]
    return jsonify({"placement": int(prediction)})

if __name__ == "__main__":
    app.run(debug=True)
