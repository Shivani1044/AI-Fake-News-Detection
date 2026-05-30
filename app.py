from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load saved model
model = pickle.load(open("model/model.pkl", "rb"))

# Load vectorizer
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    # Convert text to vector
    data = vectorizer.transform([news])

    # Predict
    prediction = model.predict(data)

    # Probability
    probability = model.predict_proba(data)

    confidence = round(max(probability[0]) * 100, 2)
    print(prediction)
    print(probability)



    if prediction[0] == 0:
        result = "Fake News"
    else:
        result = "Real News"

    return render_template(
        'result.html',
        prediction=result,
        confidence=confidence
    )

if __name__ == '__main__':
    app.run(debug=True)