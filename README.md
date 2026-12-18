# Fake News Detection and Mitigation System

## M516 – Business Project in Big Data & AI

This project develops a machine learning and natural language processing (NLP) system to support digital media content moderation. It classifies news articles as potentially real or potentially fake and provides recommendations for independent verification and manual review.

## Dataset

The project uses the publicly available ISOT Fake News Dataset from the University of Victoria.

Dataset source: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/

Download the dataset containing `True.csv` and `Fake.csv`. Place both files in a ZIP archive named `News-_dataset.zip` for the Colab notebook upload step.

| Dataset stage | Articles |
|---|---:|
| Original dataset | 44,898 |
| Real news (original) | 21,417 |
| Fake news (original) | 23,481 |
| After initial cleaning | 38,637 |
| After final preprocessing | 38,364 |
| Training set | 30,691 |
| Testing set | 7,673 |

Target labels: `0` = real news; `1` = fake news.

## Methodology

1. Load and combine the datasets and assign binary labels.
2. Assess data quality, remove blank articles and duplicates, and perform exploratory data analysis.
3. Combine headlines and article text, normalise text and reduce explicit Reuters source identifiers.
4. Apply a stratified 80:20 train-test split with random state 42.
5. Extract up to 20,000 TF-IDF features using unigrams, bigrams and English stop-word removal. Fit the vectoriser on training data only.
6. Train Multinomial Naive Bayes, Logistic Regression and Linear SVM.
7. Perform stratified five-fold cross-validation using pipelines that fit TF-IDF within each training fold.
8. Evaluate the models on held-out testing data and select the deployment model using cross-validation F1-score.
9. Integrate Linear SVM into a Gradio application and provide mitigation recommendations.

## Model performance

The following results are from the held-out ISOT test set of 7,673 articles.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.9565 | 0.9480 | 0.9567 | 0.9524 | 0.9893 |
| Logistic Regression | 0.9871 | 0.9933 | 0.9782 | 0.9857 | 0.9986 |
| Linear SVM | 0.9926 | 0.9960 | 0.9877 | 0.9918 | 0.9993 |

Linear SVM was selected based on its mean cross-validation F1-score of 0.9888. It produced 14 false positives and 43 false negatives on the held-out test set.

## Repository structure

```text
M516-Fake-News-Detection/
├── M516_Fake_News_Detection.ipynb
├── app.py
├── requirements.txt
├── README.md
├── models/
│   ├── best_model.pkl
│   └── tfidf.pkl
└── results/
```

## Installation and usage

### Run the trained application locally

Install Python and open a terminal in the repository directory. Ensure both saved model files are present in `models/`.

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local URL displayed in the terminal. Enter a news headline and/or article and submit it for screening. The application returns a classification and a mitigation recommendation.

### Reproduce the training in Google Colab

1. Open the project notebook in Google Colab (CPU runtime is sufficient).
2. Upload `News-_dataset.zip` when prompted.
3. Execute the notebook cells in order, including the model training, evaluation and export steps.
4. Download the exported project ZIP and retain the trained model and vectoriser files.

The notebook uses `google.colab` utilities, which are provided by Colab rather than required for the standalone application.

## Application functionality testing

Three illustrative tests were completed: real news classification, fake news classification and empty input validation. All three returned the expected outputs. These demonstrations are not evidence of general performance on external news sources.

## Limitations and responsible use

The dataset is historical and politically concentrated. Publisher-specific vocabulary, topic bias and near-duplicate articles may remain after preprocessing. Independent external validation has not been performed. The system provides preliminary screening indicators, not verified factual judgements. Human review and independent evidence checking remain necessary before moderation decisions are made. Only load trusted Joblib model files.

## Video demonstration

Add the video demonstration URL here before submission.
