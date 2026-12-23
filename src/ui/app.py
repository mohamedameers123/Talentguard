import streamlit as st
import requests

API_URL="http://host.docker.internal:8000/predict"

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="🧑‍💼",
    layout="wide",
)

st.title("🧑‍💼 Employee Attrition Prediction System 🧑‍💼")
st.write(
    "Enter Employee Details and click predict button to check whether the employee is likely to leave or stay"
)


st.divider()
with st.form("Predict Form"):
    col1,col2=st.columns(2)
    with col1:
        Age = st.number_input("Age",
                              18,
                              65,
                              30)
        BusinessTravel= st.selectbox("BusinessTravel",
                                     ['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'])
        DailyRate= st.number_input("DailyRate",value=802)
        Department= st.selectbox("Department",
                                 ['Sales', 'Research & Development', 'Human Resources'])
        DistanceFromHome= st.number_input("DistanceFromHome",value=10)
        Education=st.selectbox("Education",[1,2,3,4,5])
        EducationField=st.selectbox("EducationField",[   'Life Sciences',            'Other',          'Medical',
        'Marketing', 'Technical Degree',  'Human Resources'])
        EmployeeCount= st.selectbox("EmployeeCount",[1])
        EmployeeNumber= st.number_input("EmployeeNumber",value=107)
        EnvironmentSatisfaction=st.selectbox("EnvironmentSatisfaction",[1,2,3,4])
        Gender=st.selectbox("Gender",['Female', 'Male'])
        HourlyRate=st.number_input("HourlyRate",value=50)
        JobInvolvement=st.selectbox("JobInvolvement",[1,2,3,4])
        JobLevel=st.selectbox("JobLevel",[1,2,3,4,5])
        JobRole=st.selectbox("JobRole",[          'Sales Executive',        'Research Scientist',
     'Laboratory Technician',    'Manufacturing Director',
    'Healthcare Representative',                   'Manager',
      'Sales Representative',         'Research Director',
           'Human Resources'])
        JobSatisfaction= st.selectbox("JobSatisfaction",[1,2,3,4])
        MaritalStatus= st.selectbox("MaritalStatus",['Single', 'Married', 'Divorced'])
    with col2:
        MonthlyIncome= st.number_input("MonthlyIncome",value=5000)
        MonthlyRate= st.number_input("MonthlyRate",value=10000)
        NumCompaniesWorked= st.number_input("NumCompaniesWorked",value=3)
        Over18=st.selectbox("Over18",["Y"])
        OverTime=st.selectbox("OverTime",['Yes', 'No'])
        PercentSalaryHike= st.number_input("PercentSalaryHike",value=20)
        PerformanceRating= st.selectbox("PerformanceRating",[1,2,3,4,5])
        RelationshipSatisfaction= st.selectbox("RelationshipSatisfaction",[1,2,3,4,5])
        StandardHours= st.number_input("StandardHours",value=80)
        StockOptionLevel= st.selectbox("StockOptionLevel",[0,1,2,3,4])
        TotalWorkingYears= st.number_input("TotalWorkingYears",value=10)
        TrainingTimesLastYear=st.number_input("TrainingTimesLastYear",value=4)
        WorkLifeBalance=st.selectbox("WorkLifeBalance",[1,2,3,4])
        YearsAtCompany=st.number_input("YearsAtCompany",value=4)
        YearsInCurrentRole=st.number_input("YearsInCurrentRole",value=8)
        YearsSinceLastPromotion=st.number_input("YearsSinceLastPromotion",value=6)
        YearsWithCurrManager=st.number_input("YearsWithCurrManager",value=9)
    submit = st.form_submit_button("Predict Attrition")
if submit:
    employee={
        "Age":Age,
        "BusinessTravel":BusinessTravel,
        "DailyRate":DailyRate,
        "Department":Department,
        "DistanceFromHome":DistanceFromHome,
        "Education":Education,
        "EducationField":EducationField,
        "EmployeeCount":EmployeeCount,
        "EmployeeNumber":EmployeeNumber,
        "EnvironmentSatisfaction":EnvironmentSatisfaction,
        "Gender":Gender,
        "HourlyRate":HourlyRate,
        "JobInvolvement":JobInvolvement,
        "JobLevel":JobLevel,
        "JobRole":JobRole,
        "JobSatisfaction":JobSatisfaction,
        "MaritalStatus": MaritalStatus,
        "MonthlyIncome":MonthlyIncome,
        "MonthlyRate":MonthlyRate,
        "NumCompaniesWorked":NumCompaniesWorked,
        "Over18":Over18,
        "OverTime":OverTime,
        "PercentSalaryHike":PercentSalaryHike,
        "PerformanceRating":PerformanceRating,
        "RelationshipSatisfaction":RelationshipSatisfaction,
        "StandardHours":StandardHours,
        "StockOptionLevel":StockOptionLevel,
        "TotalWorkingYears":TotalWorkingYears,
        "TrainingTimesLastYear":TrainingTimesLastYear,
        "WorkLifeBalance":WorkLifeBalance,
        "YearsAtCompany":YearsAtCompany,
        "YearsInCurrentRole":YearsInCurrentRole,
        "YearsSinceLastPromotion":YearsSinceLastPromotion,
        "YearsWithCurrManager":YearsWithCurrManager
    }


    try:
        response =requests.post(API_URL,json=employee)
        if response.status_code ==200:
            result =response.json()
            st.divider()
            if result["prediction"]==1:
                st.error(result["result"])
            else:
                st.success(result["result"])
            st.metric("Confidence",f"{result["confidence"]:.2f}%")


        else:
            st.error("Something went wrong")
            st.write(response.text)

    except:
        st.error("Unable to connect FastAPI server")
        st.info("Start the FastAPI UVIcorn server")