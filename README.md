# Heart Health Analyzer

An educational machine learning application that predicts a heart disease class based on user-provided health parameters.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Streamlit

## Project Overview
The application uses a Random Forest Classifier trained on a heart disease dataset. Users can enter eight health-related parameters through a Streamlit interface and view the model's predicted class.

## Project Files
- `heart.py` – Model training script.
- `heart.csv` – Dataset.
- `heart_model.pkl` – Saved trained model.
- `front.py` – Streamlit application.
- `requirements.txt` – Required Python libraries.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
python -m streamlit run front.py
```

