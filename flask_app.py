import pickle
from flask import Flask, request, render_template

from model import dtc_model

app = Flask(__name__)

dtc_model = pickle.load(open('dtc_trained_model.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def predict_breast_cancer():
    if request.method == 'GET':
        return render_template('breast_cancer_predictor.html')

    elif request.method == 'POST':
        r = float(request.form['radius'])
        t = float(request.form['texture'])
        p = float(request.form['perimeter'])
        a = float(request.form['area'])
        s = float(request.form['smoothness'])

        op_arr = dtc_model.predict([[r,t,p,a,s]])
        op = op_arr[0]
        if op == 0:
            result = "⚠️ The tumor is malignant — the person MAY have breast cancer."

        else:
            result = "✅ The tumor is benign — the person does NOT have breast cancer."

        return render_template("prediction_result.html", prediction = result)

if __name__ == '__main__':
    app.run(debug=True)