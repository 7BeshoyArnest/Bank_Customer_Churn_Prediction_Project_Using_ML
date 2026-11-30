# Bank Customer Churn Prediction

This project uses machine learning to predict which bank customers are likely to leave (churn), using the public Churn_Modelling dataset (10,000 customers, 14 columns; 2,037 churned).

## Pipeline

- Dropped ID columns (RowNumber, CustomerId, Surname); no missing values found.
- 
- One-hot encoded Geography and Gender.
- 
- Balanced the classes with SMOTE (7,963 samples per class).
- 
- Split 80/20 (random_state=42) and scaled features with StandardScaler.

## Models compared (test set)

| Model | Accuracy | Precision |

|---|---|---|

| Logistic Regression | 77.2% | 76.7% |

| SVM | 83.9% | 84.4% |

| KNN | 81.1% | 80.1% |

| Decision Tree | 82.3% | 81.1% |

| Random Forest (best) | 87.0% | 86.5% |

| Gradient Boosting | 83.9% | 83.6% |

## Limitations

SMOTE was applied before the train/test split, so test scores are probably optimistic. Only accuracy and precision (plus recall/F1 for logistic
regression) were computed. A better version would split first, rebalance only the training data, and use cross-validation.

## Deployment

The Random Forest model is served through a Flask API (`app.py`) with Swagger docs (`/apidocs`) and input validation. `test_api.py` tests the endpoint.

## Dataset

https://www.kaggle.com/code/nasirislamsujan/bank-customer-churn-prediction/input 
