import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Paths
MODEL_PATH = "news_model.pkl"
VEC_PATH = "news_vectorizer.pkl"
DATA_PATH = "fake_or_real_news.csv"

# Load or train model
def load_or_train_model(model_type="Decision Tree"):
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VEC_PATH)
    else:
        df = pd.read_csv(DATA_PATH)
        X, y = df['text'], df['label']
        vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
        X_vec = vectorizer.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

        if model_type == "Decision Tree":
            model = DecisionTreeClassifier()
        elif model_type == "Random Forest":
            model = RandomForestClassifier()
        else:
            model = LogisticRegression(max_iter=200)

        model.fit(X_train, y_train)

        # Save model and vectorizer
        joblib.dump(model, MODEL_PATH)
        joblib.dump(vectorizer, VEC_PATH)

    return model, vectorizer

# Predict function
def predict_news():
    article = text_box.get("1.0", tk.END).strip()
    if not article:
        messagebox.showwarning("Input Error", "Please enter some news text.")
        return

    selected_model = model_var.get()
    model, vectorizer = load_or_train_model(selected_model)
    article_vec = vectorizer.transform([article])
    prediction = model.predict(article_vec)[0]
    probas = model.predict_proba(article_vec)[0]
    confidence = max(probas) * 100

    messagebox.showinfo("Prediction",
        f"🧠 The news is **{prediction.upper()}**\nConfidence: {confidence:.2f}%")

# GUI Setup
root = tk.Tk()
root.title("📰 Enhanced Fake News Detector")
root.geometry("700x500")

# Heading
heading = tk.Label(root, text="Fake News Detection System", font=("Arial", 18, "bold"))
heading.pack(pady=10)

# Model selection
model_var = tk.StringVar(value="Decision Tree")
model_label = tk.Label(root, text="Select Model:", font=("Arial", 12))
model_label.pack()

model_dropdown = ttk.Combobox(root, textvariable=model_var, state="readonly",
                              values=["Decision Tree", "Random Forest", "Logistic Regression"])
model_dropdown.pack(pady=5)

# Text input
text_label = tk.Label(root, text="Enter News Text Below:", font=("Arial", 14))
text_label.pack(pady=10)

text_box = tk.Text(root, height=12, width=70, wrap=tk.WORD, font=("Arial", 12))
text_box.pack(pady=10)

# Predict Button
predict_btn = tk.Button(root, text="🔮 Predict News", font=("Arial", 14), command=predict_news)
predict_btn.pack(pady=15)

# Footer
footer = tk.Label(root, text="Model & TF-IDF saved as pickle for future use", font=("Arial", 10), fg="gray")
footer.pack(pady=5)

root.mainloop()
