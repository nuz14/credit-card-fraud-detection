
from flask import Flask, request, render_template_string
import joblib
import numpy as np
import os

app = Flask(__name__)

model = joblib.load("fraud_model.pkl")

PAGE = """
<h1>Credit Card Fraud Detection</h1>
<p>Enter transaction details to check for possible fraud.</p>

<form method="POST">
{% for i in range(30) %}
    <label>Feature {{ i }}:</label>
    <input type="number" step="any" name="f{{ i }}" required>
    <br><br>
{% endfor %}
<button type="submit">Check Transaction</button>
</form>

{% if result %}
<h2>{{ result }}</h2>
<p>Fraud probability: {{ probability }}%</p>
{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = probability = None

    if request.method == "POST":
        values = [
            float(request.form[f"f{i}"])
            for i in range(30)
        ]

        prediction = model.predict([values])[0]
        probability = round(
            model.predict_proba([values])[0][1] * 100, 2
        )

        result = (
            "⚠️ Potential Fraud Detected"
            if prediction == 1
            else "✅ Transaction Appears Normal"
        )

    return render_template_string(
        PAGE, result=result, probability=probability
    )

if __name__ == "__main__":
    app.run()
