from fastapi import FastAPI
import pickle
import uvicorn


with open('xgb_model.bin', 'rb') as f_in:
    pipline = pickle.load(f_in)

app = FastAPI()
@app.get("/")
def read_root():
    return "Hello, XGBoost Purchase Intention Model!"

@app.post("/predict")
def predict(data: dict):
    y_pred_prob = pipline.predict_proba([data])[:, 1][0]
    return {
            'purchase_intention_probability': float(y_pred_prob),
            'purchase_intention_prediction': int(y_pred_prob >= 0.3)
        }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)