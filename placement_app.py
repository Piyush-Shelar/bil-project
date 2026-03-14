import tkinter as tk
from tkinter import ttk, messagebox
import pickle
import numpy as np
import pandas as pd

class PlacementPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Student Placement Prediction System")
        self.root.geometry("700x800")
        self.root.resizable(False, False)

        # Set style
        self.root.configure(bg='#f0f0f0')

        # Load model and preprocessing objects
        self.load_models()

        # Create UI
        self.create_widgets()

    def load_models(self):
        try:
            print("Loading models...")
            self.model = pickle.load(open('placement_model.pkl', 'rb'))
            self.scaler = pickle.load(open('scaler.pkl', 'rb'))
            self.label_encoders = pickle.load(open('label_encoders.pkl', 'rb'))
            self.feature_cols = pickle.load(open('feature_columns.pkl', 'rb'))
            print("✅ Models loaded successfully!")

            # Store original categories for display
            self.categories = {}
            for col, encoder in self.label_encoders.items():
                self.categories[col] = list(encoder.classes_)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load models: {str(e)}\n\nPlease run train_model.py first!")
            self.root.quit()

    def create_widgets(self):
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill=tk.X)

        title_label = tk.Label(title_frame, text="🎓 Student Placement Predictor",
                               font=("Arial", 20, "bold"), fg="white", bg='#2c3e50')
        title_label.pack(pady=20)

        # Create main frame with scrollbar
        main_canvas = tk.Canvas(self.root, bg='#f0f0f0')
        scrollbar = tk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        scrollable_frame = tk.Frame(main_canvas, bg='#f0f0f0')

        scrollable_frame.bind(
            "<Configure>",
            lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
        )

        main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        main_canvas.configure(yscrollcommand=scrollbar.set)

        main_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Input fields frame
        input_frame = tk.Frame(scrollable_frame, bg='white', relief=tk.GROOVE, bd=2)
        input_frame.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

        tk.Label(input_frame, text="Enter Student Details", font=("Arial", 16, "bold"),
                 bg='white', fg='#2c3e50').pack(pady=10)

        self.entries = {}

        # Create input fields based on feature columns
        for i, col in enumerate(self.feature_cols):
            frame = tk.Frame(input_frame, bg='white')
            frame.pack(fill=tk.X, padx=20, pady=5)

            # Format column name for display
            display_name = col.replace('_', ' ').title()

            tk.Label(frame, text=f"{display_name}:", font=("Arial", 11),
                     bg='white', width=20, anchor='w').pack(side=tk.LEFT)

            # Create appropriate input widget
            if col in self.categories:
                # Categorical field - use Combobox
                self.entries[col] = ttk.Combobox(frame, values=self.categories[col],
                                                 font=("Arial", 11), width=25)
                self.entries[col].pack(side=tk.LEFT, padx=5)
                if self.categories[col]:
                    self.entries[col].set(self.categories[col][0])
            else:
                # Numerical field - use Entry
                self.entries[col] = tk.Entry(frame, font=("Arial", 11), width=27, relief=tk.SUNKEN, bd=2)
                self.entries[col].pack(side=tk.LEFT, padx=5)
                # Insert default value
                self.entries[col].insert(0, "0")

        # Buttons frame
        button_frame = tk.Frame(scrollable_frame, bg='#f0f0f0')
        button_frame.pack(pady=20)

        # Predict button
        predict_btn = tk.Button(button_frame, text="🔮 Predict Placement",
                                command=self.predict_placement,
                                font=("Arial", 14, "bold"), bg='#27ae60', fg='white',
                                padx=30, pady=10, cursor='hand2')
        predict_btn.pack(side=tk.LEFT, padx=10)

        # Clear button
        clear_btn = tk.Button(button_frame, text="🗑️ Clear",
                              command=self.clear_fields,
                              font=("Arial", 12), bg='#e67e22', fg='white',
                              padx=20, pady=10, cursor='hand2')
        clear_btn.pack(side=tk.LEFT, padx=10)

        # Result frame
        self.result_frame = tk.Frame(scrollable_frame, bg='white', relief=tk.GROOVE, bd=2)
        self.result_frame.pack(padx=20, pady=20, fill=tk.X)

        tk.Label(self.result_frame, text="Prediction Result", font=("Arial", 14, "bold"),
                 bg='white', fg='#2c3e50').pack(pady=10)

        self.result_label = tk.Label(self.result_frame, text="Awaiting input...",
                                     font=("Arial", 18, "bold"), bg='white', fg='#7f8c8d')
        self.result_label.pack(pady=10)

        self.probability_label = tk.Label(self.result_frame, text="",
                                          font=("Arial", 12), bg='white', fg='#34495e')
        self.probability_label.pack(pady=5)

        # Status bar
        self.status_bar = tk.Label(self.root, text="Ready", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def predict_placement(self):
        try:
            self.status_bar.config(text="Processing...")
            self.root.update()

            # Get input values and create a DataFrame with proper column names
            input_dict = {}
            validation_errors = []

            for col in self.feature_cols:
                value = self.entries[col].get().strip()

                if col in self.categories:
                    # Encode categorical values
                    if value not in self.categories[col]:
                        validation_errors.append(f"Invalid {col}: {value}")
                        continue
                    encoded = self.label_encoders[col].transform([value])[0]
                    input_dict[col] = encoded
                else:
                    # Numerical values
                    try:
                        val = float(value)
                        input_dict[col] = val
                    except ValueError:
                        validation_errors.append(f"Invalid number for {col}: {value}")

            if validation_errors:
                messagebox.showerror("Input Error", "\n".join(validation_errors))
                self.status_bar.config(text="Error in input")
                return

            # Create DataFrame with proper column names
            input_df = pd.DataFrame([input_dict])

            # Ensure columns are in the same order as during training
            input_df = input_df[self.feature_cols]

            # Scale the input using DataFrame
            input_scaled = self.scaler.transform(input_df)

            # Make prediction
            prediction = self.model.predict(input_scaled)[0]
            probability = self.model.predict_proba(input_scaled)[0]

            # Display result
            if prediction == 1:
                result_text = "✅ PLACED"
                result_color = "#27ae60"
                bg_color = "#e8f8f5"
            else:
                result_text = "❌ NOT PLACED"
                result_color = "#e74c3c"
                bg_color = "#fdedec"

            self.result_frame.configure(bg=bg_color)
            self.result_label.config(text=result_text, fg=result_color, bg=bg_color)

            # Show probabilities
            prob_text = f"Placement Probability: {probability[1] * 100:.2f}%\n"
            prob_text += f"Not Placed Probability: {probability[0] * 100:.2f}%"
            self.probability_label.config(text=prob_text, bg=bg_color)

            self.status_bar.config(text="Prediction completed")

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")
            self.status_bar.config(text="Prediction failed")

    def clear_fields(self):
        # Clear all entry fields
        for col, entry in self.entries.items():
            if col in self.categories:
                if self.categories[col]:
                    entry.set(self.categories[col][0])
            else:
                entry.delete(0, tk.END)
                entry.insert(0, "0")

        # Reset result display
        self.result_frame.configure(bg='white')
        self.result_label.config(text="Awaiting input...", fg='#7f8c8d', bg='white')
        self.probability_label.config(text="", bg='white')
        self.status_bar.config(text="Fields cleared")

# Run the application
if __name__ == "__main__":
    root = tk.Tk()
    app = PlacementPredictorApp(root)
    root.mainloop()