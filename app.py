from flask import Flask, render_template, request # type: ignore
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('house_price_model.pkl')

# Load column names
columns = joblib.load('model_columns.pkl')

# Features exposed to the user
input_fields = [
    {'name': 'OverallQual', 'label': 'Overall Quality'},
    {'name': 'GrLivArea', 'label': 'Living Area (sq ft)'},
    {'name': 'GarageCars', 'label': 'Garage Cars'},
    {'name': 'TotalBsmtSF', 'label': 'Basement Area (sq ft)'},
    {'name': 'FullBath', 'label': 'Full Baths'},
    {'name': 'YearBuilt', 'label': 'Year Built'},
]


@app.route('/')
def home():
    return render_template('index.html', fields=input_fields)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Build a full input row for the model, filling non-requested columns with zeros.
        data = {col: 0.0 for col in columns}

        for field in input_fields:
            value = float(request.form[field['name']])
            data[field['name']] = value

        final_data = pd.DataFrame([data], columns=columns)

        # Prediction
        prediction = model.predict(final_data)[0]

        return render_template(
            'result.html',
            prediction=round(prediction, 2)
        )

    except Exception as e:
        return f"Error: {e}"


if __name__ == '__main__':
    app.run(debug=True)