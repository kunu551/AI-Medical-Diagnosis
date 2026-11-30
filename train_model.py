import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from ucimlrepo import fetch_ucirepo

os.makedirs('models', exist_ok=True)

# ---------------- HEART DISEASE MODEL ----------------
print('Downloading UCI Heart Disease dataset...')
heart = fetch_ucirepo(id=45)
Xh = heart.data.features.copy()
yh = heart.data.targets.iloc[:, 0].copy()

# Convert all columns to numeric where possible and turn missing markers into NaN.
Xh = Xh.apply(pd.to_numeric, errors='coerce')
yh = pd.to_numeric(yh, errors='coerce')

# UCI target: 0 = no disease, 1-4 = presence. We make a binary educational classifier.
yh = (yh > 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    Xh, yh, test_size=0.2, random_state=42, stratify=yh
)

heart_model = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=2000))
])
heart_model.fit(X_train, y_train)
heart_acc = accuracy_score(y_test, heart_model.predict(X_test))
joblib.dump(heart_model, 'models/heart_model.pkl')
joblib.dump(list(Xh.columns), 'models/heart_columns.pkl')
print(f'Heart model saved. Test accuracy: {heart_acc:.2%}')

# ---------------- BREAST CANCER MODEL ----------------
print('Loading Breast Cancer Wisconsin diagnostic dataset...')
bc = load_breast_cancer()
Xc = pd.DataFrame(bc.data, columns=bc.feature_names)
# sklearn target: 0 = malignant, 1 = benign
# We keep this mapping in the app.
yc = bc.target

X_train, X_test, y_train, y_test = train_test_split(
    Xc, yc, test_size=0.2, random_state=42, stratify=yc
)

cancer_model = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=5000))
])
cancer_model.fit(X_train, y_train)
cancer_acc = accuracy_score(y_test, cancer_model.predict(X_test))
joblib.dump(cancer_model, 'models/cancer_model.pkl')
joblib.dump(list(Xc.columns), 'models/cancer_columns.pkl')
print(f'Cancer model saved. Test accuracy: {cancer_acc:.2%}')

print('\nDone! Models are inside the models/ folder.')
