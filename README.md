# Bank Customer Churn Prediction

Machine learning models that predict which bank customers are likely to leave (churn), with a Flask API and a small desktop GUI for predictions.

## Dataset

- Source: [Churn_Modelling dataset (Kaggle)](https://www.kaggle.com/code/nasirislamsujan/bank-customer-churn-prediction/input)
  
- 10,000 customers, 14 columns. 2,037 customers churned (about 20%).
  
- Features used: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary. Target: Exited.

## Method

1. Drop ID columns (RowNumber, CustomerId, Surname). No missing values.                                                                           
2. One-hot encode Geography and Gender (11 features in total).                                                                                   
3. Split first: 80/20 train/test, stratified, `random_state=42`. The test set (2,000 customers) is never resampled.                               
4. Balance the training set only with SMOTE (6,370 customers per class).                                                                         
5. Scale features with `StandardScaler`, fitted on the training set only.                                                                        
6. Train Logistic Regression, SVC, KNN, Decision Tree, Random Forest and Gradient Boosting.                                                      
7. Evaluate on the untouched test set with accuracy, precision, recall and F1. Churners are a minority, so accuracy alone is misleading.

## Results (test set, churn class)

| Model | Accuracy | Precision | Recall | F1 |

| --- | --- | --- | --- | --- |

| Logistic Regression | 0.734 | 0.394 | 0.575 | 0.468 |

| SVC | 0.812 | 0.532 | 0.654 | 0.587 |

| KNN | 0.763 | 0.441 | 0.614 | 0.513 |

| Decision Tree | 0.738 | 0.401 | 0.590 | 0.478 |

| Random Forest | 0.819 | 0.548 | 0.627 | 0.585 |

| Gradient Boosting | 0.810 | 0.524 | 0.686 | 0.594 |

For comparison, a Random Forest trained without resampling gets accuracy 0.865, precision 0.783, recall 0.462 and F1 0.581. It misses more churners but raises fewer false alarms. SMOTE trades precision for recall.

Random Forest has the best accuracy and precision of the six models. Gradient Boosting has slightly higher recall and F1. The saved model is the Random Forest.

## Project structure

- `Bank_Customer_Churn_prediction.ipynb`: preprocessing, split, SMOTE, training, evaluation. It saves the model (`churn_predict_model`) and the scaler (`churn_scaler`).
  
- `app.py`: Flask API with Swagger docs. It loads the model and the scaler, scales the input the same way as in training, then predicts.
  
- `test_api.py`: example request to the API.
  
- The notebook also includes a Tkinter form that takes the customer details and shows the prediction.
  
- `requirements.txt`: dependencies.

## Run it

```bash
pip install -r requirements.txt
```

1. Run the notebook once to create `churn_predict_model` and `churn_scaler` in the project folder.                                               
2. Start the API:

```bash
python app.py
```

3. Open `http://127.0.0.1:5000/apidocs` for Swagger, or run `python test_api.py` to send a sample request.

## Limitations

- One public dataset from a single bank, so results may not carry over to other data.
  
- Default model settings, no hyperparameter tuning or cross-validation.
  
- Precision is around 55%, so about 4 in 10 customers flagged as likely to leave would have stayed. A real use case would tune the decision threshold to the cost of a missed churner versus a false alarm.
