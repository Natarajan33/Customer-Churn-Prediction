from flask import Flask, render_template, request
import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

app = Flask(__name__)

with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)

le_gender = LabelEncoder()
le_partner = LabelEncoder()
le_dependents = LabelEncoder()
le_phone_service = LabelEncoder()
le_multiple_lines = LabelEncoder()
le_internet_service = LabelEncoder()
le_online_security = LabelEncoder()
le_online_backup = LabelEncoder()
le_device_protection = LabelEncoder()
le_tech_support = LabelEncoder()
le_streaming_tv = LabelEncoder()
le_streaming_movies = LabelEncoder()
le_contract = LabelEncoder()
le_paperless_billing = LabelEncoder()
le_payment_method = LabelEncoder()

scaler = StandardScaler()

@app.route('/')
def home():
    return render_template('index.html', prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    features = [x for x in request.form.values()]
    
    input_data = pd.DataFrame([features], columns=['customerID','gender', 'SeniorCitizen', 'Partner', 'Dependents', 
                                                   'tenure', 'PhoneService', 'MultipleLines', 'InternetService',
                                                   'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
                                                   'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling',
                                                   'PaymentMethod', 'MonthlyCharges', 'TotalCharges'])
    
    input_data['gender'] = le_gender.fit_transform(input_data['gender'])
    input_data['Partner'] = le_partner.fit_transform(input_data['Partner'])
    input_data['Dependents'] = le_dependents.fit_transform(input_data['Dependents'])
    input_data['PhoneService'] = le_phone_service.fit_transform(input_data['PhoneService'])
    input_data['MultipleLines'] = le_multiple_lines.fit_transform(input_data['MultipleLines'])
    input_data['InternetService'] = le_internet_service.fit_transform(input_data['InternetService'])
    input_data['OnlineSecurity'] = le_online_security.fit_transform(input_data['OnlineSecurity'])
    input_data['OnlineBackup'] = le_online_backup.fit_transform(input_data['OnlineBackup'])
    input_data['DeviceProtection'] = le_device_protection.fit_transform(input_data['DeviceProtection'])
    input_data['TechSupport'] = le_tech_support.fit_transform(input_data['TechSupport'])
    input_data['StreamingTV'] = le_streaming_tv.fit_transform(input_data['StreamingTV'])
    input_data['StreamingMovies'] = le_streaming_movies.fit_transform(input_data['StreamingMovies'])
    input_data['Contract'] = le_contract.fit_transform(input_data['Contract'])
    input_data['PaperlessBilling'] = le_paperless_billing.fit_transform(input_data['PaperlessBilling'])
    input_data['PaymentMethod'] = le_payment_method.fit_transform(input_data['PaymentMethod'])

    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    input_data[numerical_cols] = scaler.fit_transform(input_data[numerical_cols])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        result = "Customer will churn."
    else:
        result = "Customer will not churn."

    return render_template('result.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
