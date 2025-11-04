- E-Commerce Purchase Intent Prediction
________________________________________

- Problem Description

E-commerce platforms collect detailed behavioral data from users as they browse products — such as pages visited, time spent, bounce rate, and whether they visit on weekdays or weekends. However, only a small portion of these visitors eventually make a purchase.

The problem is to predict whether a user session will lead to a purchase based on browsing behavior.
Accurately identifying high-intention buyers allows online stores to:
	•	Personalize recommendations
	•	Trigger special offers or reminders
	•	Allocate advertising budget more efficiently
	•	Improve conversion rates

This project builds a machine-learning system that takes a visitor’s session features and predicts the probability that they will complete a purchase. The system is trained, evaluated, and then deployed as a real-time web service that can be integrated into an e-commerce platform.

______

- Solution Overview

We use user-behavior data to train multiple ML models (Logistic Regression, Random Forest, and XGBoost), evaluate them on real metrics, select the best performing one, and deploy it behind a FastAPI endpoint packaged with Docker for reproducibility and production use.
______

- Project Overview

We built an end-to-end machine learning pipeline:
	1.	Data preprocessing & feature engineering
	2.	Model training with:
	    •	Logistic Regression
	    •	Random Forest
	    •	XGBoost
	3.	Model tuning and evaluation
	4.	Selecting the best model
	5.	Saving the model (.bin)
	6.	Serving predictions via FastAPI
	7.	Packaging everything in Docker for easy deployment

⸻

- Dataset
	•	Sessions from an e-commerce website
	•	Features:
	•	User behavior metrics (PageValues, ExitRates, etc.)
	•	Session info (Month, VisitorType, Weekend, etc.)
	•	Target: Revenue (1 = purchase, 0 = no purchase)

⸻

- Data Preparation
	•	Converted columns to lowercase
	•	Encoded categorical features with DictVectorizer
	•	Train/Validation/Test split (60/20/20)
	•	Prepared dictionary-based sparse features for XGBoost.
_____

- Model Performance

Logistic Regression
	•	Accuracy: 0.8666
	•	Precision: 0.5616
	•	Recall: 0.7128
	•	F1 Score: 0.6282

Random Forest
	•	Accuracy: 0.8941
	•	Precision: 0.6335
	•	Recall: 0.7846
	•	F1 Score: 0.7010

XGBoost (Final Model)
	•	Accuracy: 0.9002
	•	Precision: 0.6532
	•	Recall: 0.7871
	•	F1 Score: 0.7139
	•	AUC: ~0.94
______

- Model Decision

XGBoost was selected as the final model because:
	•	It produced the highest accuracy
	•	It provided the highest recall, with strong precision — making it very effective at identifying users likely to purchase
	•	It achieved the best F1 score and AUC, showing balanced performance

This is important because in e-commerce, missing potential buyers (recall) is more costly than making a few extra marketing attempts.
______

- Deployment Steps

	1.	Created a FastAPI service that loads the model and serves predictions
	2.	Set up a Python environment using uv and pyproject.toml
	3.	Packaged everything into a Docker image so the project can be run anywhere

The API exposes:
	•	GET / → service check
	•	POST /predict → make a purchase prediction
______
- Environment Setup & Dependencies

You can run this project easily using Docker — no need to install Python, uv, or dependencies manually.

1. Build the Docker Image
```
docker build -t purchase-intent-app .
```
2. Run the Container
```
docker run -d -p 8080:8080 purchase-intent-app
```
______
- Next Enhancements

	•	Add SHAP explainability
	•	Add Streamlit user interface
	•	Deploy container to cloud (AWS / Azure / GCP)
	•	Add CI/CD pipeline
______

Author

Adham Mahgoub