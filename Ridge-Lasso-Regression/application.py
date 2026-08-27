from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model and scaler
model = pickle.load(open("ridge.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))


@app.route("/", methods=["GET", "POST"])
def predict_datapoint():

    prediction = None
    error = None

    if request.method == "POST":
        try:
            Temperature = float(request.form["Temperature"])
            RH = float(request.form["RH"])
            Ws = float(request.form["Ws"])
            Rain = float(request.form["Rain"])
            FFMC = float(request.form["FFMC"])
            DMC = float(request.form["DMC"])
            ISI = float(request.form["ISI"])
            Classes = int(request.form["Classes"])
            Region = int(request.form["Region"])

            input_data = np.array([[
                Temperature,
                RH,
                Ws,
                Rain,
                FFMC,
                DMC,
                ISI,
                Classes,
                Region
            ]])

            input_scaled = scaler.transform(input_data)

            prediction = model.predict(input_scaled)[0]

            prediction = round(float(prediction), 2)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)