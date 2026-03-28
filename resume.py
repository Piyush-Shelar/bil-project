import os
import json
import pickle
import fitz  # PyMuPDF
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from groq import Groq

# --- Configuration ---
# Set your Groq API Key here or as an environment variable GROQ_API_KEY
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

# Model File Paths
MODEL_PATH = "placement_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "label_encoders.pkl"
COLUMNS_PATH = "feature_columns.pkl"

class ResumePredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Resume Placement Predictor")
        self.root.geometry("600x700")
        self.root.configure(bg="#f0f2f5")

        self.setup_ui()
        self.load_models()

    def setup_ui(self):
        # Header
        header = tk.Label(self.root, text="Resume Placement Predictor", font=("Helvetica", 20, "bold"), bg="#1a73e8", fg="white", pady=20)
        header.pack(fill=tk.X)

        # Main Frame
        main_frame = tk.Frame(self.root, bg="#f0f2f5", padx=30, pady=30)
        main_frame.pack(expand=True, fill=tk.BOTH)

        # API Key Field (Optional if not set)
        if not GROQ_API_KEY:
            api_frame = tk.Frame(main_frame, bg="#f0f2f5")
            api_frame.pack(fill=tk.X, pady=(0, 20))
            tk.Label(api_frame, text="Groq API Key:", bg="#f0f2f5", font=("Helvetica", 10)).pack(side=tk.LEFT)
            self.api_key_entry = tk.Entry(api_frame, show="*", font=("Helvetica", 10), width=40)
            self.api_key_entry.pack(side=tk.LEFT, padx=10)

        # Upload Button
        self.upload_btn = tk.Button(main_frame, text="Upload Resume (PDF)", command=self.handle_upload, 
                                   font=("Helvetica", 12, "bold"), bg="#34a853", fg="white", 
                                   padx=20, pady=10, relief=tk.FLAT, cursor="hand2")
        self.upload_btn.pack(pady=20)

        # Status Label
        self.status_var = tk.StringVar(value="Ready to upload")
        self.status_label = tk.Label(main_frame, textvariable=self.status_var, bg="#f0f2f5", font=("Helvetica", 10, "italic"))
        self.status_label.pack()

        # Separator
        ttk.Separator(main_frame, orient='horizontal').pack(fill='x', pady=30)

        # Prediction Display
        tk.Label(main_frame, text="Placement Probability", font=("Helvetica", 14), bg="#f0f2f5").pack()
        
        self.prob_var = tk.StringVar(value="0%")
        self.prob_label = tk.Label(main_frame, textvariable=self.prob_var, font=("Helvetica", 48, "bold"), bg="#f0f2f5", fg="#1a73e8")
        self.prob_label.pack(pady=10)

        self.result_label = tk.Label(main_frame, text="", font=("Helvetica", 14, "bold"), bg="#f0f2f5")
        self.result_label.pack()

        # Feature Summary Area
        tk.Label(main_frame, text="Extracted Features:", font=("Helvetica", 10, "bold"), bg="#f0f2f5").pack(anchor=tk.W, pady=(20, 5))
        self.feature_text = tk.Text(main_frame, height=8, font=("Courier", 9), state=tk.DISABLED, bg="#ffffff")
        self.feature_text.pack(fill=tk.BOTH)

    def load_models(self):
        try:
            self.model = pickle.load(open(MODEL_PATH, "rb"))
            self.scaler = pickle.load(open(SCALER_PATH, "rb"))
            self.encoders = pickle.load(open(ENCODER_PATH, "rb"))
            self.feature_cols = pickle.load(open(COLUMNS_PATH, "rb"))
            print("Models loaded successfully.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model files: {e}\nEnsure .pkl files are in the same directory.")
            self.root.destroy()

    def handle_upload(self):
        file_path = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if not file_path:
            return

        # Check API Key
        api_key = GROQ_API_KEY
        if not api_key:
            api_key = self.api_key_entry.get()
            if not api_key:
                messagebox.showwarning("Warning", "Please enter your Groq API Key.")
                return

        self.process_resume(file_path, api_key)

    def process_resume(self, file_path, api_key):
        self.status_var.set("Extracting text...")
        self.root.update_idletasks()

        try:
            # 1. Extract Text
            doc = fitz.open(file_path)
            raw_text = ""
            for page in doc:
                raw_text += page.get_text()
            
            if not raw_text.strip():
                raise ValueError("Could not extract any text from the PDF.")

            # 2. Parse features with Groq
            self.status_var.set("Parsing features with LLM...")
            self.root.update_idletasks()
            features = self.get_features_from_llm(raw_text, api_key)

            # 3. Preprocess and Predict
            self.status_var.set("Predicting placement probability...")
            self.root.update_idletasks()
            
            # Show features in UI
            self.update_feature_display(features)
            
            # Map Categorical Values
            mapped_features = self.map_categorical_features(features)
            
            # Create DataFrame in correct order
            # Ensure all expected columns are present (even if dummy)
            for col in self.feature_cols:
                if col not in mapped_features:
                    mapped_features[col] = 0
            
            input_df = pd.DataFrame([mapped_features])[self.feature_cols]
            
            # Scale
            X_scaled = self.scaler.transform(input_df)
            
            # Predict
            prob = self.model.predict_proba(X_scaled)[0][1] # Probability of 'Placed' (class 1)
            
            # Update UI
            percent = round(prob * 100, 2)
            self.prob_var.set(f"{percent}%")
            
            if percent >= 50:
                self.result_label.config(text="HIGH CHANCE OF PLACEMENT", fg="#34a853")
            else:
                self.result_label.config(text="LOW CHANCE OF PLACEMENT", fg="#ea4335")
            
            self.status_var.set("Success!")

        except Exception as e:
            self.status_var.set("Error occurred.")
            messagebox.showerror("Error", str(e))

    def get_features_from_llm(self, text, api_key):
        client = Groq(api_key=api_key)
        
        prompt = f"""
        Extract the following features from the graduation student's resume text. 
        Return ONLY a valid JSON object. Do not include any explanation or markdown formatting.
        
        Fields to extract:
        - Age (integer)
        - Gender (Must be "Male" or "Female")
        - Degree (Must be one of: "B.Tech", "BCA", "MCA", "B.Sc")
        - Branch (Must be one of: "ECE", "ME", "Civil", "CSE", "IT")
        - CGPA (float, 0-10)
        - Internships (count, integer)
        - Projects (count, integer)
        - Coding_Skills (Rating 1-10, integer)
        - Communication_Skills (Rating 1-10, integer)
        - Aptitude_Test_Score (Rating 1-100, integer)
        - Soft_Skills_Rating (Rating 1-10, integer)
        - Certifications (Count of certifications, integer)
        - Backlogs (Count of active/past backlogs, integer)

        Rules:
        - If a value is missing, use a neutral average: Age=21, CGPA=7.0, Skills=5, Scores=50, Counts=0.
        - Map "Computer Science", "CSE", "CS" etc. to "CSE".
        - Map "Electronics", "ECE", "ETC" etc. to "ECE".
        - Map "Mechanical" to "ME".
        - Map "Information Technology" to "IT".
        - Map "Bachelor of Technology", "BTech" to "B.Tech".
        - Map "Master of Computer Applications" to "MCA".
        - Map "Bachelor of Computer Applications" to "BCA".

        Resume Text:
        {text[:5000]}  # Limiting text to 5000 chars
        """

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={"type": "json_object"}
        )

        response_text = completion.choices[0].message.content
        return json.loads(response_text)

    def map_categorical_features(self, features):
        processed = features.copy()
        for col, encoder in self.encoders.items():
            val = str(processed.get(col, ""))
            # Handle mapping variants if LLM didn't catch them
            if col == "Gender":
                if "male" in val.lower() and "female" not in val.lower(): val = "Male"
                elif "female" in val.lower(): val = "Female"
            
            # Graceful mapping based on encoder classes
            classes = list(encoder.classes_)
            if val not in classes:
                # If value not in classes, pick the closest or the first one as fallback
                print(f"Warning: Category '{val}' not found in encoder for '{col}'. Falling back.")
                # We could try a case-insensitive match
                matched = False
                for c in classes:
                    if c.lower() == val.lower():
                        val = c
                        matched = True
                        break
                if not matched:
                    val = classes[0] # Fallback to first class (e.g., first degree or gender)
            
            processed[col] = encoder.transform([val])[0]
        
        # Ensure all numerical values are numeric
        numerical_cols = ["Age", "CGPA", "Internships", "Projects", "Coding_Skills", 
                        "Communication_Skills", "Aptitude_Test_Score", "Soft_Skills_Rating", 
                        "Certifications", "Backlogs"]
        for col in numerical_cols:
            try:
                processed[col] = float(processed.get(col, 0))
            except:
                processed[col] = 0.0
                
        return processed

    def update_feature_display(self, features):
        self.feature_text.config(state=tk.NORMAL)
        self.feature_text.delete(1.0, tk.END)
        self.feature_text.insert(tk.END, json.dumps(features, indent=4))
        self.feature_text.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    app = ResumePredictorApp(root)
    root.mainloop()
