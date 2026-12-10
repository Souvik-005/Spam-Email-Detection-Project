# 📧 Spam Email Detection System

A Flask web app that uses Machine Learning to classify email text as Spam or Not Spam.

## Screenshots

| Home Page | Prediction Result |
|:---:|:---:|
| ![Home page](Screenshot/home.png) | ![Prediction result](Screenshot/result.png) |

## How It Works
The model uses 57 features, including word frequencies, special characters (such as ! and $) and runs of capital letters.

## Model Results
- Dataset: UCI Spambase (4,601 emails), 80/20 train-test split
- Compared 8 model configurations; Random Forest performed best
- Accuracy 94.8%, precision 95.3%, recall 91.1%

## Built With
Python, Flask, Scikit-learn, Pandas, NumPy

## Run Locally
```
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000

## Team
Built with [Subal Pal](https://github.com/subal708)