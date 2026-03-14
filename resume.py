import tkinter as tk
from tkinter import filedialog
import pdfplumber
import docx
import re
import joblib
import pickle
import pandas as pd

resume_features={}


def upload_resume():
    global resume_features

    file_path = filedialog.askopenfilename(
        title="Select Resume",
        filetypes=[("PDF files","*.pdf"),("Word files","*.docx")]
    )

    if file_path:
        resume_label.config(text="Resume Selected:\n" + file_path)

        text = extract_resume_text(file_path)

        resume_features = extract_fields(text)

        print("Extracted Features:")
        print(resume_features)

        combine_data()


def extract_resume_text(file):
    text = ""

    if file.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text

    elif file.endswith(".docx"):
        doc = docx.Document(file)
        for para in doc.paragraphs:
            text += para.text + "\n"

    return text

def extract_fields(text):
    data = {}

    # CGPA
    cgpa = re.search(r'(cgpa|gpa)[^\d]*([0-9]\.?[0-9]*)', text.lower())
    data["CGPA"] = float(cgpa.group(2)) if cgpa else 0

    # Internships
    data["Internships"] = text.lower().count("intern")

    # Projects
    data["Projects"] = text.lower().count("project")

    # Certifications
    data["Certifications"] = text.lower().count("certification")

    # Coding Skills
    coding_skills = ["python", "java", "c++", "javascript", "sql", "react"]
    skill_count = 0

    for skill in coding_skills:
        if skill in text.lower():
            skill_count += 1

    data["Coding_Skills"] = skill_count

    # Communication skills (approx)
    communication_keywords = ["communication", "presentation", "teamwork"]
    comm = 0
    for word in communication_keywords:
        if word in text.lower():
            comm += 1

    data["Communication_Skills"] = comm

    # Soft skills
    soft_keywords = ["leadership", "management", "teamwork", "adaptability"]
    soft = 0
    for word in soft_keywords:
        if word in text.lower():
            soft += 1

    data["Soft_Skills"] = soft

    # Backlogs (usually not present)
    backlog = re.search(r'backlogs[: ]*(\d+)', text.lower())
    data["Backlogs"] = int(backlog.group(1)) if backlog else 0

    return data

def combine_data():

    age = int(age_entry.get())
    degree = degree_entry.get()

    combined_data = {
        "Age": age,
        "Degree": degree
    }

    combined_data.update(resume_features)

    print("\nFinal Combined Data:")
    print(combined_data)



    model = pickle.load(open('placement_model.pkl', 'rb'))

    scaler = pickle.load(open('scaler.pkl', 'rb'))
    encoders = pickle.load(open('label_encoders.pkl', 'rb'))
    feature_cols = pickle.load(open('feature_columns.pkl', 'rb'))
    degree = degree_entry.get().strip()

    try:
        degree_encoded = encoders['Degree'].transform([degree])[0]
    except:
        result_label.config(text="Invalid Degree Entered")
        return

    input_df = pd.DataFrame([{
        "Age": age,
        "Degree": degree_encoded,
        "CGPA": combined_data["CGPA"],
        "Internships": combined_data["Internships"],
        "Projects": combined_data["Projects"],
        "Coding_Skills": combined_data["Coding_Skills"],
        "Communication_Skills": combined_data["Communication_Skills"],
        "Soft_Skills": combined_data["Soft_Skills"],
        "Certifications": combined_data["Certifications"],
        "Backlogs": combined_data["Backlogs"]
    }])

    input_df = input_df.reindex(columns=feature_cols)

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    print("Prediction:", prediction)

    if prediction[0] == 1:
        result_label.config(text="Student Likely to be Placed")
    else:
        result_label.config(text="Student Not Likely to be Placed")


root = tk.Tk()
root.title("Student Placement Predictor")
root.geometry("500x300")

tk.Label(root,text="Age").pack()
age_entry = tk.Entry(root)
age_entry.pack()

tk.Label(root,text="Degree").pack()
degree_entry = tk.Entry(root)
degree_entry.pack()


upload_btn = tk.Button(root, text="Upload Resume", command=upload_resume)
upload_btn.pack(pady=20)

resume_label = tk.Label(root, text="No Resume Selected")
resume_label.pack()

result_label = tk.Label(root,text="")
result_label.pack(pady=10)

root.mainloop()