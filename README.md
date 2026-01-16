# 🩺 Breast Cancer Classification using Neural Network

This project is a **Breast Cancer Classification Web Application** built using a **Neural Network (TensorFlow/Keras)** and deployed with **Streamlit**.
The model predicts whether a tumor is **Benign** or **Malignant** based on medical input features.

---

## 🚀 Project Overview

* **Dataset**: Breast Cancer Wisconsin Dataset
  (`sklearn.datasets.load_breast_cancer`)
* **Model**: Artificial Neural Network (ANN)
* **Frameworks**: TensorFlow, Keras
* **Deployment**: Streamlit
* **Language**: Python 3.10

---

## 🧠 Features Used (30)

The model uses all **30 features** from the dataset, including:

* Mean Radius, Mean Texture, Mean Perimeter, Mean Area
* Mean Smoothness, Mean Compactness, Mean Concavity
* Radius Error, Texture Error, Perimeter Error
* Worst Radius, Worst Texture, Worst Area, Worst Concavity
* and more…

---

## 📁 Project Structure

```
Breast_cancer_classification/
│
├── app.py                 # Streamlit application
├── README.md              # Project documentation
├── requirements.txt       # Dependencies
├── .gitignore             # Ignored files
│
└── models/
    ├── breast_cancer_model.h5   # Trained neural network model
    └── scaler.pkl               # Fitted StandardScaler
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone <your-repo-url>
cd Breast_cancer_classification
```

### 2️⃣ Create virtual environment

```bash
python -m venv venv
```

### 3️⃣ Activate virtual environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Streamlit App

```bash
streamlit run app.py
```

The app will open automatically in your browser.

---

## 📊 Model Workflow

1. User enters 30 feature values
2. Input is scaled using a **pre-fitted StandardScaler**
3. Neural Network predicts probability
4. Output:

   * 🟢 Benign Tumor
   * 🔴 Malignant Tumor

---

## 📌 Notes

* The **scaler.pkl** file is already fitted during training (Colab)
* Do **not retrain or refit** during deployment
* Python version recommended: **3.10.x**

---

## 🛠 Tech Stack

* Python
* TensorFlow / Keras
* NumPy
* Scikit-learn
* Streamlit
* Joblib

---

## 📈 Future Improvements

* Add feature descriptions & ranges
* Improve UI with sliders
* Add confidence score
* Deploy on **Streamlit Cloud**

---

## 👨‍💻 Author

**Sayan Rana**
Machine Learning Enthusiast

---

⭐ If you like this project, consider giving it a star!
