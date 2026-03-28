import os
import json
import pickle
import fitz  # PyMuPDF
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
import ttkbootstrap as tb
from ttkbootstrap.constants import *
from groq import Groq
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.tree import plot_tree

# --- Configuration ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL_PATH = "placement_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "label_encoders.pkl"
COLUMNS_PATH = "feature_columns.pkl"
METADATA_PATH = "model_metadata.pkl"

class ResumeDashboardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Resume Placement Predictor Dashboard")
        self.root.geometry("1100x750")
        
        # Apply theme
        self.style = tb.Style(theme="cosmo")
        
        self.load_models()
        self.setup_ui()
        
    def load_models(self):
        try:
            self.model = pickle.load(open(MODEL_PATH, "rb"))
            self.scaler = pickle.load(open(SCALER_PATH, "rb"))
            self.encoders = pickle.load(open(ENCODER_PATH, "rb"))
            self.feature_cols = pickle.load(open(COLUMNS_PATH, "rb"))
            self.metadata = pickle.load(open(METADATA_PATH, "rb"))
            print("Model artifacts and metadata loaded.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model files: {e}")
            self.root.destroy()

    def setup_ui(self):
        # Sidebar Frame
        self.sidebar = tb.Frame(self.root, bootstyle="dark", width=250)
        self.sidebar.pack(side=LEFT, fill=Y)
        self.sidebar.pack_propagate(False)

        # App Title in Sidebar
        tb.Label(self.sidebar, text="ML Dashboard", font=("Helvetica", 16, "bold"), 
         bootstyle="inverse-dark").pack(pady=20)

        # Navigation Buttons
        nav_buttons = [
            ("Dashboard", self.show_dashboard_page),
            ("Feature Importance", self.show_importance_page),
            ("Decision Path", self.show_decision_path_page),
            ("Accuracy", self.show_accuracy_page),
            ("Classification Report", self.show_report_page)
        ]

        self.pages = {}
        for text, command in nav_buttons:
            btn = tb.Button(self.sidebar, text=text, bootstyle="link-light", 
                            command=command, cursor="hand2")
            btn.pack(fill=X, padx=10, pady=5)

        # Main Content Area
        self.content_frame = tb.Frame(self.root, padding=20)
        self.content_frame.pack(side=RIGHT, expand=True, fill=BOTH)

        # Initialize with Dashboard Page
        self.show_dashboard_page()

    def clear_content(self):
        for widget in self.content_frame.winfo_children():
            widget.destroy()

    # --- Page 1: Dashboard ---
    def show_dashboard_page(self):
        self.clear_content()
        
        header = tb.Frame(self.content_frame)
        header.pack(fill=X, pady=(0, 20))
        
        tb.Label(header, text="Resume Placement Predictor", font=("Helvetica", 20, "bold"), 
                 bootstyle="primary").pack(side=LEFT)
        
        main_content = tb.Frame(self.content_frame)
        main_content.pack(expand=True, fill=BOTH)
        
        left_side = tb.Frame(main_content)
        left_side.pack(side=LEFT, fill=Y, padx=(0, 20))
        
        self.upload_btn = tb.Button(left_side, text="Upload Resume (PDF)", command=self.handle_upload, 
                                    bootstyle="success", padding=10)
        self.upload_btn.pack(pady=20, fill=X)
        
        self.status_var = tk.StringVar(value="Ready to upload")
        tb.Label(left_side, textvariable=self.status_var, font=("Helvetica", 9, "italic")).pack()

        # Extracted Features Box
        tb.Label(left_side, text="Extracted Features:", font=("Helvetica", 10, "bold")).pack(anchor=W, pady=(20, 5))
        self.feature_text = tk.Text(left_side, height=20, width=40, font=("Courier", 9), state=DISABLED)
        self.feature_text.pack(fill=BOTH, expand=True)

        # Right side: Gauge
        right_side = tb.Frame(main_content)
        right_side.pack(side=LEFT, expand=True, fill=BOTH)
        
        self.gauge_frame = tb.Frame(right_side)
        self.gauge_frame.pack(expand=True, fill=BOTH)
        
        self.draw_gauge(self.gauge_frame, 0, "Placement Probability")

    def draw_gauge(self, parent, value, title):
        # Clear previous plot if any
        for widget in parent.winfo_children():
            widget.destroy()

        fig, ax = plt.subplots(figsize=(6, 4), subplot_kw={'projection': 'polar'})
        
        # Gauge logic
        colors = ['#ea4335', '#fbbc05', '#34a853'] # Red, Yellow, Green
        # 0 to 1 -> 0 to 100%
        # Polar plot mapping: 0 to pi
        
        # Background wedges
        ax.bar([0, np.pi/2, np.pi], [1, 1, 1], width=np.pi/2, bottom=2, 
               color=colors, align='edge', alpha=0.3)
        
        # Needles
        pos = (1 - value) * np.pi # Invert because 0 is right, pi is left
        ax.annotate("", xytext=(0, 0), xy=(pos, 2.8),
                    arrowprops=dict(arrowstyle="wedge,tail_width=0.5", color="black", shrinkA=0))

        # Text in center
        ax.text(0, -0.5, f"{int(value*100)}%", horizontalalignment='center', 
                verticalalignment='center', fontdict={'size': 24, 'weight': 'bold'})
        
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylim(-1, 3)
        ax.spines['polar'].set_visible(False)
        plt.title(title, pad=20, fontdict={'size': 14, 'weight': 'bold'})
        
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=BOTH, expand=True)

    def handle_upload(self):
        file_path = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if not file_path: return

        # Check API Key
        api_key = GROQ_API_KEY
        if not api_key:
            api_key = tb.dialogs.Querybox.get_string("Enter Groq API Key", "Groq API Key:")
            if not api_key: return

        self.process_resume(file_path, api_key)

    def process_resume(self, file_path, api_key):
        self.status_var.set("Extracting text...")
        self.root.update_idletasks()
        try:
            doc = fitz.open(file_path)
            raw_text = "".join([page.get_text() for page in doc])
            if not raw_text.strip(): raise ValueError("Empty PDF")

            self.status_var.set("Parsing with LLM...")
            self.root.update_idletasks()
            features = self.get_features_from_llm(raw_text, api_key)
            
            self.update_feature_display(features)
            
            self.status_var.set("Predicting...")
            self.root.update_idletasks()
            
            mapped_features = self.map_categorical_features(features)
            for col in self.feature_cols:
                if col not in mapped_features: mapped_features[col] = 0
            
            input_df = pd.DataFrame([mapped_features])[self.feature_cols]
            X_scaled = self.scaler.transform(input_df)
            X_scaled_df = pd.DataFrame(X_scaled, columns=self.feature_cols)
            prob = self.model.predict_proba(X_scaled_df)[0][1]
            
            self.draw_gauge(self.gauge_frame, prob, "Placement Probability")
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
        {text[:5000]}
        """

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        return json.loads(completion.choices[0].message.content)

    def map_categorical_features(self, features):
        processed = features.copy()
        for col, encoder in self.encoders.items():
            val = str(processed.get(col, list(encoder.classes_)[0]))
            if val not in encoder.classes_: val = encoder.classes_[0]
            processed[col] = encoder.transform([val])[0]
        for col in self.feature_cols:
            if col not in self.encoders:
                try: processed[col] = float(processed.get(col, 0))
                except: processed[col] = 0.0
        return processed

    def update_feature_display(self, features):
        self.feature_text.config(state=NORMAL)
        self.feature_text.delete(1.0, tk.END)
        self.feature_text.insert(tk.END, json.dumps(features, indent=4))
        self.feature_text.config(state=DISABLED)

    # --- Page 2: Feature Importance ---
    def show_importance_page(self):
        self.clear_content()
        tb.Label(self.content_frame, text="Feature Importance", font=("Helvetica", 18, "bold")).pack(pady=(0, 20))
        
        df = self.metadata['feature_importance_df'].sort_values('importance', ascending=True)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(df['feature'], df['importance'], color='skyblue')
        ax.set_xlabel('Importance Score')
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=self.content_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=BOTH, expand=True)

    # --- Page 3: Decision Path ---
    def show_decision_path_page(self):
        self.clear_content()
        tb.Label(self.content_frame, text="Decision Path (First Tree)", font=("Helvetica", 18, "bold")).pack(pady=(0, 20))
        
        fig, ax = plt.subplots(figsize=(8, 5))
        plot_tree(self.model.estimators_[0], feature_names=self.feature_cols, 
                  class_names=['Not Placed', 'Placed'], filled=True, max_depth=2, ax=ax, fontsize=9)
        
        tb.Label(self.content_frame, text="This diagram shows a simplified version of the logic used by the model (Depth: 2).", 
                 font=("Helvetica", 10, "italic")).pack(pady=10)
        
        canvas = FigureCanvasTkAgg(fig, master=self.content_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=BOTH, expand=True)

    # --- Page 4: Accuracy ---
    def show_accuracy_page(self):
        self.clear_content()
        tb.Label(self.content_frame, text="Model Performance: Accuracy", font=("Helvetica", 18, "bold")).pack(pady=(0, 20))
        
        gauge_frame = tb.Frame(self.content_frame)
        gauge_frame.pack(expand=True, fill=BOTH)
        
        self.draw_gauge(gauge_frame, self.metadata['test_accuracy'], "Overall Test Accuracy")

    # --- Page 5: Classification Report ---
    def show_report_page(self):
        self.clear_content()
        tb.Label(self.content_frame, text="Classification Report", font=("Helvetica", 18, "bold")).pack(pady=(0, 20))
        
        report_frame = tb.Frame(self.content_frame, bootstyle="light", padding=20)
        report_frame.pack(expand=True, fill=BOTH)
        
        report_text = self.metadata['classification_report_text']
        # Using a Text widget for better visibility and formatting
        text_area = tb.Text(report_frame, font=("Courier New", 12, "bold"), height=20, width=80)
        text_area.insert(tk.END, report_text)
        text_area.config(state=DISABLED)
        text_area.pack(expand=True, fill=BOTH)

if __name__ == "__main__":
    root = tb.Window(themename="cosmo")
    app = ResumeDashboardApp(root)
    root.mainloop()
