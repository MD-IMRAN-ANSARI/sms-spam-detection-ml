# SMS Spam Detection Using Machine Learning

A machine learning project focused on classifying SMS messages as **Ham (legitimate)** or **Spam (unwanted)**. The project investigates text preprocessing, feature extraction, multiple machine learning algorithms, and multi-domain training to improve classification performance across different datasets.

## Project Overview

SMS spam detection is a text classification problem in which messages are analysed and assigned to one of two categories:

- **Ham:** Legitimate messages.
- **Spam:** Unwanted or unsolicited messages.

The primary objective of this project is to develop and evaluate machine learning models for SMS spam classification and investigate how training data from different domains affects model generalization.

The experiments initially focus on a single dataset and subsequently explore multi-domain training using three distinct datasets: DS1, DS2, and DS3.

## Objectives

- Perform exploratory data analysis (EDA) on SMS datasets.
- Clean and preprocess raw SMS messages.
- Apply tokenization and stop-word removal.
- Explore Bag of Words (BoW) and TF-IDF feature extraction.
- Develop and compare different machine learning classifiers.
- Perform hyperparameter tuning and feature engineering.
- Investigate model performance across different datasets.
- Evaluate domain-balanced training as an approach to improving cross-dataset performance.

## Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Machine Learning Workflow

The project follows these major stages:

1. **Data Collection and Exploration:** Load datasets and examine their structure, class distribution, missing values, duplicate records, and message characteristics.

2. **Data Cleaning:** Reconstruct message text where necessary, handle missing values, remove duplicate records, and prepare the classification labels.

3. **Text Preprocessing:** Normalize text, handle URLs and email addresses, expand common contractions, tokenize messages, and investigate stop-word removal.

4. **Feature Extraction:** Apply Bag of Words and TF-IDF to convert text messages into numerical representations.

5. **Model Development:** Train and compare multiple machine learning classifiers.

6. **Model Evaluation:** Evaluate models using accuracy, precision, recall, F1-score, confusion matrices, ROC-AUC, and Average Precision.

7. **Model Improvement:** Investigate hyperparameter tuning, feature engineering, and multi-domain training strategies.

8. **Final Evaluation:** Compare the original DS1-only model with improved models across DS1, DS2, and DS3.

## Machine Learning Models

The project investigates the following algorithms:

- Multinomial Naive Bayes
- Logistic Regression
- Decision Tree
- Random Forest
- Linear Support Vector Machine (Linear SVM)

The final multi-domain approach uses a Linear SVM with word-level and character-level TF-IDF representations, together with an engineered digit-count feature.

## Experimental Approach

The experiments are organised into two main approaches:

### Track A: DS1-Only Training

The model is trained using DS1 and evaluated on test data from DS1, DS2, and DS3. This experiment investigates how a model trained on one dataset performs when evaluated on different data distributions.

### Track B: Multi-Domain Training

The model is trained using data from DS1, DS2, and DS3. Domain-balanced sample weighting is applied to reduce the influence of differences in dataset sizes.

The final configuration uses:

- Model: Linear SVM
- Feature representation: Word-level TF-IDF and character-level TF-IDF
- Additional numerical feature: Digit count
- Regularization parameter: C = 1.0
- Training strategy: Domain-balanced multi-domain training

## Final Model Performance

The final model was evaluated on a combined test set containing 4,613 messages.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 97.20% |
| Spam Precision | 95.83% |
| Spam Recall | 94.
