# SMS Spam Detection Using Machine Learning

A machine learning project focused on classifying SMS messages as **Ham (legitimate)** or **Spam (unwanted)**. The project investigates text preprocessing, feature extraction, multiple machine learning algorithms, and multi-domain training to improve classification performance across different datasets.

## Project Overview

SMS spam detection is a text classification problem in which messages are analysed and assigned to one of two categories:

- **Ham:** Legitimate messages.
- **Spam:** Unwanted or unsolicited messages.

The primary objective of this project is to develop and evaluate machine learning models for SMS spam classification and investigate how training data from different domains affects classification performance.

The experiments follow two approaches:

- **Track A:** Training and evaluation using a single dataset (DS1).
- **Track B:** Multi-domain training using three datasets (DS1, DS2, and DS3).

The two tracks allow us to investigate the effect of training data diversity on model performance across different datasets.

## Project Objectives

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
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Machine Learning Workflow

The project follows these major stages:

1. **Data Collection and Exploration:** Load datasets and examine their structure, class distribution, missing values, duplicate records, and message characteristics.

2. **Data Cleaning:** Reconstruct message text where necessary, handle missing values, remove duplicate records, and prepare classification labels.

3. **Text Preprocessing:** Normalize text, handle URLs and email addresses, expand common contractions, tokenize messages, and investigate stop-word removal.

4. **Feature Extraction:** Apply Bag of Words and TF-IDF to convert text messages into numerical representations.

5. **Model Development:** Train and compare multiple machine learning classifiers.

6. **Model Evaluation:** Evaluate models using accuracy, precision, recall, F1-score, confusion matrices, ROC-AUC, and Average Precision.

7. **Model Improvement:** Investigate hyperparameter tuning, feature engineering, and multi-domain training strategies.

8. **Final Evaluation:** Compare the original DS1-only approach with the multi-domain training approach across DS1, DS2, and DS3.

## Machine Learning Models

The project investigates the following algorithms:

- Multinomial Naive Bayes
- Logistic Regression
- Decision Tree
- Random Forest
- Linear Support Vector Machine (Linear SVM)

The final Track B approach uses a Linear SVM with word-level and character-level TF-IDF representations, together with an engineered digit-count feature.

## Experimental Approaches

### Track A: DS1-Only Training

Track A uses DS1 as the training dataset. The model is evaluated on test data from DS1, DS2, and DS3 to investigate how a model trained on one dataset performs across different data distributions.

**Developed by:** Masuma Khatun

### Track B: Multi-Domain Training

Track B uses data from DS1, DS2, and DS3 for model training. Domain-balanced sample weighting is applied to reduce the influence of differences in dataset sizes.

The final configuration uses:

- **Model:** Linear SVM
- **Feature representation:** Word-level TF-IDF and character-level TF-IDF
- **Additional numerical feature:** Digit count
- **Regularization parameter:** C = 1.0
- **Training strategy:** Domain-balanced multi-domain training

**Developed by:** Md Imran Ansari

## Final Track B Model Performance

The final model was evaluated on a combined test set containing 4,613 messages.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 97.20% |
| Spam Precision | 95.83% |
| Spam Recall | 94.31% |
| Spam F1-score | 95.06% |
| Macro F1-score | 96.56% |
| ROC-AUC | 99.17% |
| Average Precision | 98.60% |

### Dataset-wise Performance

| Dataset | Test Records | Accuracy | Spam F1-score |
|---|---:|---:|---:|
| DS1 | 1,026 | 99.22% | 96.80% |
| DS2 | 60 | 95.00% | 95.52% |
| DS3 | 3,527 | 96.65% | 94.86% |

### Comparison: Track A vs. Track B

The multi-domain approach substantially improved Spam F1-score compared with the original DS1-only model.

| Dataset | Track A Spam F1 | Track B Spam F1 |
|---|---:|---:|
| DS1 | 97.56% | 96.80% |
| DS2 | 4.73% | 95.52% |
| DS3 | 46.80% | 94.86% |

These results demonstrate the importance of training data diversity when developing text classification models.

**Evaluation note:** Track B includes examples from all three datasets during training. Its test results therefore measure performance on held-out records from represented domains, not generalization to completely unseen domains. DS2 has only 60 test records, so its result should be interpreted cautiously.

## Repository Structure

```text
sms-spam-detection-ml/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── SMS_Spam_Detection.ipynb
│
├── documentation/
│   ├──  ML SMS Spam Detection Project.pdf
│   └── SMS Spam Detection Project Presentation.pptx
│
├── images/
│   │
│   ├── workflow.png
│   │
│   └── eda/
│       │
│       ├── distributions/
│       │   ├── target_variable_distribution.png
│       │   ├── message_length_distribution.png
│       │   ├── word_count_distribution.png
│       │   ├── digit_count_distribution.png
│       │   ├── uppercase_count_distribution.png
│       │   └── special_char_count_distribution.png
│       │
│       ├── boxplots/
│       │   ├── mgs_length_boxplot.png
│       │   ├── word_count_boxplot.png
│       │   ├── digit_count_boxplot.png
│       │   ├── uppercase_count_boxplot.png
│       │   └── special_char_count_boxplot.png
│       │
│       ├── class_comparison/
│       │   ├── msg_length_vs_v1.png
│       │   ├── word_count_vs_v1.png
│       │   ├── digit_count_vs_v1.png
│       │   ├── uppercase_count_vs_v1.png
│       │   └── special_char_count_vs_v1.png
│       │
│       └── correlation_matrix.png
│
└── data/
    └── README.md

```

## How to Explore the Project

The primary implementation is provided as a Jupyter Notebook developed in Google Colab.

1. Open the notebook from the `notebooks/` directory.
2. Open it using Google Colab or Jupyter Notebook.
3. Upload the required datasets when prompted by the notebook.
4. Execute the notebook cells in sequence to explore the analysis, experiments, and evaluation results.

The notebook uses Google Colab's file-upload functionality in several sections, so it is designed around that environment.

## Limitations

- The study uses three distinct datasets and does not cover the full diversity of real-world SMS messages.
- DS2 contains relatively few records, limiting the reliability of its evaluation.
- The final multi-domain evaluation does not establish performance on completely unseen domains.
- TF-IDF captures statistical text patterns but does not explicitly understand semantic context.
- Performance on languages not represented in the training data has not been established.

## Future Work

Potential directions for further development include:

- Expanding the dataset with additional languages, including Hindi and Bengali.
- Investigating multilingual transformer models such as mBERT.
- Exploring additional SMS-specific features.
- Investigating domain adaptation and transfer learning.
- Evaluating the model on larger, independent datasets.
- Developing a web or mobile application for real-time SMS classification.

## Project Documentation

Detailed project documentation and original experimental outputs are available in the `documentation/` directory.

## Team Members and Contributions

This project was developed collaboratively as an academic group project.

### 1. Md Imran Ansari
**Contribution: Track B — Multi-Domain Training**

- Developed the Track B multi-domain training approach.
- Implemented domain-balanced training using DS1, DS2, and DS3.
- Worked on feature engineering, model development, and experimentation.
- Conducted model evaluation and performance analysis.
- Analysed improvements in cross-dataset classification performance.

### 2. Masuma Khatun
**Contribution: Track A — DS1-Only Training**

- Developed the Track A single-domain training approach using DS1.
- Worked on the initial machine learning approach and its evaluation.

### 3. Amina Khatun
**Contribution: Track A — DS1-Only Training**

- Developed the Track A single-domain training approach using DS1.
- Worked on the initial machine learning approach and its evaluation.

### 4. Md Nurjamal Ali Mondal

- Contributed to project presentation preparation.
- Contributed to written project documentation.

## Author and Repository Maintainer

**Md Imran Ansari**

BCA Student | Machine Learning | Python | Software Development

---

*This project was developed for academic and learning purposes as an exploration of machine learning techniques for SMS spam classification.*
