import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')


print("Loading your dataset...")
df = pd.read_csv('train.csv')  

print("\nDataset Info:")
print(f"Total records: {len(df)}")
print(f"Columns: {df.columns.tolist()}")


df = df.dropna()


categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()


if 'student_id' in numerical_cols:
    numerical_cols.remove('student_id')
if 'Placement_Status' in categorical_cols:
    categorical_cols.remove('Placement_Status')

print(f"\nCategorical columns: {categorical_cols}")
print(f"Numerical columns: {numerical_cols}")


label_encoders = {}
for col in categorical_cols:
    label_encoders[col] = LabelEncoder()
    df[col] = label_encoders[col].fit_transform(df[col])


df['Placement_Status'] = df['Placement_Status'].map({'Placed': 1, 'Not Placed': 0})


feature_cols = categorical_cols + numerical_cols
X = df[feature_cols]
y = df['Placement_Status']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)


print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.2f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Placed', 'Placed']))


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

model_metadata = {
    'test_accuracy': accuracy_score(y_test, y_pred),
    'classification_report_text': classification_report(y_test, y_pred, target_names=['Not Placed', 'Placed']),
    'feature_importance_df': pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
}

# 2. Save the metadata
pickle.dump(model_metadata, open('model_metadata.pkl', 'wb'))
print("✅ Dashboard metadata saved.")