
from imblearn.over_sampling import SMOTE
from collections import Counter


def apply_smote(X_train,y_train):
    print("Class Distribution before smote")
    print(Counter(y_train))


    smote=SMOTE(random_state=42)
    X_train,y_train=smote.fit_resample(X_train,y_train)

    print("Class Distribution after smote")
    print(Counter(y_train))

    return X_train,y_train


