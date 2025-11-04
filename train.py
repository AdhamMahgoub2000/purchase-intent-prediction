import pandas as pd
import numpy as np 
from sklearn.metrics import mutual_info_score, confusion_matrix,roc_auc_score,roc_curve,classification_report
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
import xgboost as xgb
import pickle
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
# load dataset
data = 'online_shoppers_intention.csv'
df   = pd.read_csv(data)

#  Data Preprocessing
df.columns = df.columns.str.lower()
for col in list(df.dtypes[df.dtypes=='object'].index):
    df[col] = df[col].str.lower()

#  Exploratory Data Analysis

categorical_features = ['month','operatingsystems','browser','region','traffictype','visitortype','weekend']
df[categorical_features] = df[categorical_features].astype(str)

numerical_features = [
    "administrative",
    "administrative_duration",
    "informational",
    "informational_duration",
    "productrelated",
    "productrelated_duration",
    "bouncerates",
    "exitrates",
    "pagevalues",
    "specialday"
]

#  split the dataset

df_fulltrain ,df_test= train_test_split(df,          test_size=0.2,  shuffle=True ,random_state=1)
df_train     ,df_val = train_test_split(df_fulltrain,test_size=0.25, shuffle=True ,random_state=1)

y_train= df_train.revenue.astype(int).values
y_val  = df_val.revenue.astype(int).values
y_test = df_test.revenue.astype(int).values

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

del df_train['revenue']
del df_val['revenue']
del df_test['revenue']




#  XGBoost model

def train(df_train, y_train,max_depth = 4,best_eta = 0.3,min_child_weight = 1):
    dict = df_train.to_dict(orient='records')

    dv=DictVectorizer(sparse=True)

    X_train = dv.fit_transform(dict)
    features = list(dv.get_feature_names_out())
    dtrain = xgb.DMatrix(X_train,label=y_train,feature_names=features)

    xgb_params = {
        'eta': best_eta, 
        'max_depth': max_depth,
        'min_child_weight': min_child_weight,
        
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'nthread': 8,
        
        'seed': 1,
        'verbosity': 1,
        }
    model = xgb.train(xgb_params, dtrain, num_boost_round=13)
    return dv , model

    



def predict(df,dv,model):
    dict = df.to_dict(orient='records')
    X = dv.transform(dict)
    features = list(dv.get_feature_names_out())
    d = xgb.DMatrix(X,feature_names=features)
    y_pred_prob = model.predict(d)
    return y_pred_prob

pipeline = Pipeline([
    ('dv', DictVectorizer()),
    ('xgb', XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.3,
        min_child_weight=1,
        objective='binary:logistic',
        eval_metric='logloss'
    ))
])

pipeline.fit(df_train.to_dict(orient="records"), y_train)



max_depth = 4
best_eta = 0.3
min_child_weight = 1

dv, model = train(df_train, y_train, max_depth, best_eta, min_child_weight)
print("Model trained")

y_pred_val = predict(df_val, dv, model)
y_pred_label = (y_pred_val >= 0.3).astype(int)

print("Accuracy:", accuracy_score(y_val, y_pred_label))
print("Precision:", precision_score(y_val, y_pred_label))
print("Recall:", recall_score(y_val, y_pred_label))
print("F1:", f1_score(y_val, y_pred_label))

with open("xgb_model.bin", "wb") as f:
    pickle.dump(pipeline, f)
