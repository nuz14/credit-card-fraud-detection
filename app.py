
from flask import Flask, request, render_template_string
import numpy as np
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Generate sample transaction data
np.random.seed(42)
n = 5000

X = np.column_stack([
    np.random.exponential(1000, n),
    np.random.randint(0, 24, n),
    np.random.poisson(2, n),
    np.random.randint(0, 2, n),
    np.random.randint(0, 2, n)
])

risk = (
    (X[:, 0] > 2000) +
    (X[:, 1] < 5) * 0.8 +
    (X[:, 2] > 4) * 1.2 +
    X[:, 3] * 0.9 +
    X[:, 4] * 0.6 +
    np.random.normal(0, 0.5, n)
)

y = (risk > 2.1).astype(int)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    class_weight="balanced"
)
model.fit(X, y)

PAGE = """
<h1>Credit Card Fraud Detection</h1>
<p>Check transactions using Machine Learning.</p>

<form method="POST">
<label>Transaction Amount:</label>
<input name="amount" type="number" required><br><br>

<label>Transaction Hour (0-23):</label>
<input name="hour" type="number" min="0" max="23" required><br><br>

<label>Transactions in Last Hour:</label>
<input name="frequency" type="number" min="0" required><br><br>

<label>New Location (1=Yes, 0=No):</label>
<input name="location" type="number" min="0" max="1" required><br><br>

<label>International Transaction (1=Yes, 0=No):</label>
<input name="international" type="number" min="0" max="1" required><br><br>

<button type="submit">Detect Fraud</button>
</form>

{% if result %}
<h2>{{ result }}</h2>
<p>Fraud Probability: {{ probability }}%</p>
{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = probability = None

    if request.method == "POST":
        values = [[
            float(request.form["amount"]),
            int(request.form["hour"]),
            int(request.form["frequency"]),
            int(request.form["location"]),
            int(request.form["international"])
        ]]

        prediction = model.predict(values)[0]
        probability = round(
            model.predict_proba(values)[0][1] * 100, 2
        )

        result = (
            "Potential Fraud Detected"
            if prediction == 1
            else "Transaction Appears Normal"
        )

    return render_template_string(
        PAGE, result=result, probability=probability
    )

if __name__ == "__main__":
    app.run()
