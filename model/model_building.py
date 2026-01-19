import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

# 1. Load Dataset
data = load_breast_cancer()
# Note: scikit-learn uses spaces in feature names
df = pd.DataFrame(data.data, columns=data.feature_names)

# 2. Corrected Feature Selection (using spaces as required by the dataset)
selected_features = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
X = df[selected_features]
y = data.target 

# 3. Scale and Train
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression()
model.fit(X_scaled, y)

# 4. Save files
joblib.dump(model, 'breast_cancer_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Success! Files saved.")