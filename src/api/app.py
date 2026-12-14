from fastapi import FastAPI
import pandas as pd
from src.api.schema import Employee_request
from src.components.pipeline_pred import pred_prob

app=FastAPI(
    title="Employee Attrition Prediction API",
    version="1.0"
)
print("api started ")
pipe=pred_prob()

@app.get("/")

def home():
    return {"message":"Welcome to Employee attrition prediction"}

@app.post("/predict")

def predict(employee: Employee_request):
    employee_data= pd.DataFrame([employee.__dict__])
    #employee_data = pd.DataFrame([employee.model_dump()])

    prediction,probability=pipe.predict(employee_data)

    if prediction ==1:
        result = "Employee likely to leave"
        confidence=probability[1]*100
    else:
        result = "Employee likely to stay"
        confidence=probability[0]*100

    return {"prediction":int(prediction),
            "confidence":round(confidence,2),
            "result":result}