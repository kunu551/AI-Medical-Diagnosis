AI MEDICAL DIAGNOSIS — SCHOOL PROJECT

This is an educational machine-learning demonstration for:
1. Heart disease classification
2. Breast cancer classification

IMPORTANT: This is NOT a medical diagnosis tool.

INSTALL
-------
1. Install Python 3.
2. Open this folder in VS Code.
3. Open Terminal in VS Code.
4. Run:
   pip install -r requirements.txt

TRAIN THE MODELS
----------------
Run:
   python train_model.py

The heart model downloads the UCI Heart Disease dataset through the ucimlrepo package.
The cancer model uses scikit-learn's Breast Cancer Wisconsin Diagnostic dataset.

RUN THE APP
-----------
Run:
   streamlit run app.py

Then open the local address shown in the terminal, usually:
   http://localhost:8501

PROJECT FLOW
------------
Patient/data values -> preprocessing -> trained ML model -> predicted class

SAFETY
------
The output is only for a school/educational demonstration. Do not use it to diagnose, treat, or rule out disease.
