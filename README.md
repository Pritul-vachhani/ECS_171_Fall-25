# Toxic Comment Classifier (ECS 171 Fall 2025 — Team 6)

##  Overview
This project builds a **Toxic Comment Classifier** that automatically detects and flags toxic or harmful comments using NLP.  
It uses Kaggle’s **Jigsaw Toxic Comment Classification** dataset and explores both traditional ML (TF-IDF + Logistic Regression) and Transformer-based models (DistilBERT).

---
### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/ecs171-toxic-comment-classifier.git
cd ecs171-toxic-comment-classifier
```

### 2. Create and Activate Environment
```bash
python -m venv venv
source venv/bin/activate       # macOS/Linux
# or
venv\Scripts\activate          # Windows

pip install -r requirements.txt

```

### 3. Download the dataset
This requires kaggle login, and you have to join the competition and select accept to T&C and make sure your phone number is verified with kaggle to be able to acces the dataset
```bash
mkdir -p data/raw
kaggle competitions download -c jigsaw-toxic-comment-classification-challenge
unzip jigsaw-toxic-comment-classification-challenge.zip -d data/raw/
```

### 4. Verify Installation in your active envirnoment
```bash
python -c "import torch, transformers, sklearn, pandas; print('Environment setup successful!')"
You should see
Environment setup successful!


### 5. Model + data files (not tracked in Git)

The following large files are **not** in the repo:

- `toxic_logreg_cv.joblib`
- `data/train_cleaned (2).csv`
- `data/test_cleaned (2).csv`

They are available at: (https://drive.google.com/drive/folders/1RMebd6V5TqJg8qaBPMCJ4D1NsdOmL8Zw?usp=sharing) in the folder:Large_Doc_that_are_not_tracked_in_Git

To run the app:

1. Download these files.
2. Place them in the project root (`ECS_171_Fall-25/`) and `data/` folder as above.
3. Start backend: `python -m uvicorn src.api:app --reload`
4. Start frontend: `cd frontend && npm run dev`




