import mlflow
import mlflow.sklearn

exp_name="Employee_attrition_prediction"
def exp_setup():
    mlflow.set_experiment(exp_name)

def log_exp(model,model_name,metrics):
    exp_setup()
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params({"model_name":model_name})
        model_parameter=model.get_params()

        for parameter_name,parameter_value in model_parameter.items():
            mlflow.log_param(parameter_name,parameter_value)
        for metrics_name,metrics_value in metrics.items():
            mlflow.log_metric(metrics_name,metrics_value)
        mlflow.sklearn.log_model(sk_model=model,name=model_name,
                                 skops_trusted_types=["sklearn.tree._tree.Tree",'imblearn.over_sampling._smote.base.SMOTE', 'imblearn.pipeline.Pipeline'])


        print(model_name)
        print(exp_name)

def main():
    print("run log_exp() from main.py")