# Disease Prediction Model (Diabetes)

A machine learning project that predicts the **likelihood of diabetes** in a patient based on medical and demographic features.  
This project automates **data preprocessing**, **model training with hyperparameter tuning**, and provides a **Streamlit web application** for real-time disease prediction.  

---

## 📂 Project Structure
```
CodeAlpha_DiseasePrediction_Diabetes/
│
├── artifacts/                  # Saved models, preprocessors, and other outputs
├── data/                       # Raw and processed datasets
│   └── diabetes.csv             # Dataset file
├── src/                        # Source code
│   ├── data_preprocessing.py   # Data cleaning & preprocessing
│   ├── train.py                # Model training & evaluation
│   ├── explain.py              # Model interpretability with SHAP
│   ├── app_streamlit.py        # Interactive Streamlit app
├── requirements.txt            # Python dependencies
├── .gitignore                  # Ignored files (large binaries, datasets, etc.)
└── README.md                   # Project documentation
```

---

## 🚀 Features
✅ Automated Data Preprocessing (handling missing values, encoding, scaling)  
✅ Model Training (RandomForest & XGBoost with hyperparameter tuning)  
✅ Model Interpretability using SHAP visualizations  
✅ Interactive Streamlit app for real-time predictions  

---

## 📊 Dataset
**Source:** Kaggle — [Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)  
**Target column:** `Outcome` (0 = No Diabetes, 1 = Diabetes)  

📁 Place your dataset in the `data/` folder:  
```
data/diabetes.csv
```

---

## 🛠️ Setup Instructions
### 1️⃣ Clone the repo
```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/CodeAlpha_DiseasePrediction_Diabetes.git
cd CodeAlpha_DiseasePrediction_Diabetes
```
### 2️⃣ Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```
### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📈 Run the Project
### Preprocess Data
```bash
python src/data_preprocessing.py --input data/diabetes.csv --out_dir artifacts
```
### Train the Model
```bash
python src/train.py --artifacts artifacts
```
### Explain Model Predictions
```bash
python src/explain.py --artifacts artifacts
```
### Run Streamlit App
```bash
streamlit run src/app_streamlit.py
```

---

## 🧑‍💻 Author
**Dhawanit Gupta** — Student at Chandigarh University | AI/ML Enthusiast  

---

## 📜 License
Licensed under the [MIT License](LICENSE).
