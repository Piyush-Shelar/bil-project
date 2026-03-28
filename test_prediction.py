import pickle
import pandas as pd
import numpy as np

# Load models
MODEL_PATH = "placement_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "label_encoders.pkl"
COLUMNS_PATH = "feature_columns.pkl"

def test_prediction():
    try:
        model = pickle.load(open(MODEL_PATH, "rb"))
        scaler = pickle.load(open(SCALER_PATH, "rb"))
        encoders = pickle.load(open(ENCODER_PATH, "rb"))
        feature_cols = pickle.load(open(COLUMNS_PATH, "rb"))
        
        print("Models loaded successfully.")
        print(f"Expected Feature Columns: {feature_cols}")
        
        # Sample extracted features from LLM
        sample_features = {
            "Student_ID": 0, # Added dummy ID if expected
            "Age": 22,
            "Gender": "Male",
            "Degree": "B.Tech",
            "Branch": "CSE",
            "CGPA": 8.5,
            "Internships": 2,
            "Projects": 3,
            "Coding_Skills": 8,
            "Communication_Skills": 7,
            "Aptitude_Test_Score": 85,
            "Soft_Skills_Rating": 9,
            "Certifications": 2,
            "Backlogs": 0
        }
        
        print(f"Sample Features: {sample_features}")
        
        # Process categorical
        processed = sample_features.copy()
        for col, encoder in encoders.items():
            val = processed.get(col)
            processed[col] = encoder.transform([val])[0]
        
        # Align with columns
        input_df = pd.DataFrame([processed])[feature_cols]
        
        # Scale
        X_scaled = scaler.transform(input_df)
        
        # Predict
        prob = model.predict_proba(X_scaled)[0][1]
        print(f"Placement Probability: {prob:.2%}")
        
        print("✅ Prediction pipeline test passed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    test_prediction()
