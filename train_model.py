import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load YOUR dataset
print("Loading your dataset...")
df = pd.read_csv('train.csv')  # Change to your file name

print("\nDataset Info:")
print(f"Total records: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# Handle missing values
df = df.dropna()

# Identify categorical and numerical columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Remove 'student_id' and 'placement_status' from features
if 'student_id' in numerical_cols:
    numerical_cols.remove('student_id')
if 'Placement_Status' in categorical_cols:
    categorical_cols.remove('Placement_Status')

print(f"\nCategorical columns: {categorical_cols}")
print(f"Numerical columns: {numerical_cols}")

# Encode categorical variables
label_encoders = {}
for col in categorical_cols:
    label_encoders[col] = LabelEncoder()
    df[col] = label_encoders[col].fit_transform(df[col])

# Encode target variable
df['Placement_Status'] = df['Placement_Status'].map({'Placed': 1, 'Not Placed': 0})

# Prepare features and target
feature_cols = categorical_cols + numerical_cols
X = df[feature_cols]
y = df['Placement_Status']

# Scale numerical features - Keep as DataFrame to preserve feature names
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Convert back to DataFrame with column names
X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# Train model
print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.2f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Placed', 'Placed']))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print("\nFeature Importance:")
print(feature_importance)

# Save everything
print("\nSaving model and preprocessing objects...")
pickle.dump(model, open('placement_model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(label_encoders, open('label_encoders.pkl', 'wb'))
pickle.dump(feature_cols, open('feature_columns.pkl', 'wb'))

print("\n✅ All files saved successfully!")