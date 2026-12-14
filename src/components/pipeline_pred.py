import joblib
import pandas as pd
from src.config.pa_th import model_tun_path,model_path

def model_name(name):
    mod_name=name+".pkl"
    return mod_name
class pred_prob:
    def __init__(self,mod_name="Random Forest.pkl"):
        self.model=joblib.load(model_tun_path/mod_name)
        self.preprocess=joblib.load(model_path/"preprocessing.pkl")
    def predict(self,emp_data:pd.DataFrame):
        transformed_data=self.preprocess.transform(emp_data)
        prediction=self.model.predict(transformed_data)[0]
        probability=self.model.predict_proba(transformed_data)[0]
        return prediction,probability

def main_pred(best_mod_name):
    emp_data={
        'Age': 25,
        'BusinessTravel': 'Travel_Rarely',
        'DailyRate': 1100,
        'Department': 'Research & Development',
        'DistanceFromHome': 12,
        'Education': 2,
        'EducationField': 'Life Sciences',
        'EmployeeCount': 1,
        'EmployeeNumber': 1001,
        'EnvironmentSatisfaction': 1,
        'Gender': 'Male',
        'HourlyRate': 65,
        'JobInvolvement': 3,
        'JobLevel': 2,
        'JobRole': 'Research Scientist',
        'JobSatisfaction': 4,
        'MaritalStatus': 'Married',
        'MonthlyIncome': 5000,
        'MonthlyRate': 14000,
        'NumCompaniesWorked': 2,
        'Over18': 'Y',
        'OverTime': 'No',
        'PercentSalaryHike': 15,
        'PerformanceRating': 3,
        'RelationshipSatisfaction': 3,
        'StandardHours': 80,
        'StockOptionLevel': 1,
        'TotalWorkingYears': 10,
        'TrainingTimesLastYear': 3,
        'WorkLifeBalance': 3,
        'YearsAtCompany': 5,
        'YearsInCurrentRole': 3,
        'YearsSinceLastPromotion': 1,
        'YearsWithCurrManager': 3
    }
    mod_name=model_name(best_mod_name)
    pipe=pred_prob(mod_name)
    prediction,probability=pipe.predict(pd.DataFrame([emp_data]))
    if prediction ==1:
        print("Employee likely to leave")
        print("Probability:",probability[1])
    else:
        print("Employee likely to stay")
        print(f"Probability:,{probability[0]*100:.2f}%")


