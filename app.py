import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='AI Medical Diagnosis', page_icon='🫀', layout='wide')

st.title('🩺 AI Medical Diagnosis')
st.caption('Educational machine-learning demonstration — not a medical diagnosis or substitute for a doctor.')

HEART_MODEL = 'models/heart_model.pkl'
HEART_COLS = 'models/heart_columns.pkl'
CANCER_MODEL = 'models/cancer_model.pkl'
CANCER_COLS = 'models/cancer_columns.pkl'

if not all(os.path.exists(p) for p in [HEART_MODEL, HEART_COLS, CANCER_MODEL, CANCER_COLS]):
    st.warning('Models are not trained yet. Run: python train_model.py')
    st.stop()

heart_model = joblib.load(HEART_MODEL)
heart_columns = joblib.load(HEART_COLS)
cancer_model = joblib.load(CANCER_MODEL)
cancer_columns = joblib.load(CANCER_COLS)

home, heart_tab, cancer_tab, about = st.tabs(['🏠 Home', '🫀 Heart Disease', '🎗️ Breast Cancer', 'ℹ️ About'])

with home:
    st.header('AI-based Health Risk Prediction')
    st.write('This project demonstrates how machine learning can classify health-related records using previously collected datasets.')
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('🫀 Heart Disease')
        st.write('Uses patient features from the UCI Heart Disease dataset to estimate whether the record is associated with heart disease.')
    with c2:
        st.subheader('🎗️ Breast Cancer')
        st.write('Uses the Breast Cancer Wisconsin Diagnostic dataset to classify a tumor record as benign or malignant.')
    st.info('For a school demonstration only. Never use these predictions to make real medical decisions.')

with heart_tab:
    st.header('🫀 Heart Disease Risk Prediction')
    st.write('Enter values for the features used by the UCI model.')

    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input('Age (years)', min_value=1, max_value=120, value=50)
        sex = st.selectbox('Sex', ['Female', 'Male'])
        cp = st.selectbox('Chest pain type', [1, 2, 3, 4], help='UCI encoding: 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic.')
        trestbps = st.number_input('Resting blood pressure (mm Hg)', min_value=50, max_value=250, value=120)
        chol = st.number_input('Serum cholesterol (mg/dl)', min_value=50, max_value=700, value=200)
    with c2:
        fbs = st.selectbox('Fasting blood sugar > 120 mg/dl?', ['No', 'Yes'])
        restecg = st.selectbox('Resting ECG result', [0, 1, 2])
        thalach = st.number_input('Maximum heart rate achieved', min_value=50, max_value=250, value=150)
        exang = st.selectbox('Exercise-induced angina?', ['No', 'Yes'])
        oldpeak = st.number_input('ST depression (oldpeak)', min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    with c3:
        slope = st.selectbox('Slope of peak exercise ST segment', [1, 2, 3])
        ca = st.selectbox('Number of major vessels (0–3)', [0, 1, 2, 3])
        thal = st.selectbox('Thal', [3, 6, 7], help='UCI encoding: 3 normal, 6 fixed defect, 7 reversible defect.')

    if st.button('🔍 Predict Heart Risk', type='primary'):
        row = {
            'age': age,
            'sex': 1 if sex == 'Male' else 0,
            'cp': cp,
            'trestbps': trestbps,
            'chol': chol,
            'fbs': 1 if fbs == 'Yes' else 0,
            'restecg': restecg,
            'thalach': thalach,
            'exang': 1 if exang == 'Yes' else 0,
            'oldpeak': oldpeak,
            'slope': slope,
            'ca': ca,
            'thal': thal,
        }
        X = pd.DataFrame([row], columns=heart_columns)
        pred = int(heart_model.predict(X)[0])
        prob = float(heart_model.predict_proba(X)[0][1]) if hasattr(heart_model, 'predict_proba') else None
        if pred == 1:
            st.error('Model result: higher predicted risk class')
        else:
            st.success('Model result: lower predicted risk class')
        if prob is not None:
            st.write(f'Model probability for the positive class: {prob:.1%}')
        st.warning('This is only a machine-learning demonstration, not a diagnosis.')

with cancer_tab:
    st.header('🎗️ Breast Cancer Classification')
    st.write('The model expects the 30 numeric measurements from the Breast Cancer Wisconsin Diagnostic dataset.')
    st.caption('For an easy school demo, the controls below use the dataset feature order. Values are initialized to the training-set median.')

    # Load medians from the model's training-compatible dataset for sensible demo defaults.
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer()
    medians = pd.DataFrame(bc.data, columns=bc.feature_names).median()

    values = {}
    cols = st.columns(3)
    for i, feature in enumerate(cancer_columns):
        with cols[i % 3]:
            values[feature] = st.number_input(feature, value=float(medians[feature]), format='%.4f')

    if st.button('🔍 Classify Tumor Record', type='primary'):
        X = pd.DataFrame([values], columns=cancer_columns)
        pred = int(cancer_model.predict(X)[0])
        probs = cancer_model.predict_proba(X)[0]
        if pred == 0:
            st.error('Model result: malignant class')
        else:
            st.success('Model result: benign class')
        st.write(f'Model probability for predicted class: {probs[pred]:.1%}')
        st.warning('This is a dataset-based classification demonstration, not a medical diagnosis.')

with about:
    st.header('About this project')
    st.markdown('''
**Technology:** Python, Pandas, scikit-learn, Streamlit and Joblib.

**Heart dataset:** UCI Heart Disease dataset.

**Cancer dataset:** Breast Cancer Wisconsin Diagnostic dataset available through scikit-learn.

**Machine-learning method:** Logistic Regression with imputation and feature scaling.

**Important:** Dataset predictions can be wrong. A real medical diagnosis requires qualified healthcare professionals and appropriate clinical tests.
''')
