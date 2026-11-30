# smote imbalance data va ha balance sa maatha use pannuvom
# edhula rendu type iruku 1 over_sampling 2 under_sampling
# over sampling na yes-10k no-2k na no->10k va maatum
# under sampling na yes-10k no-2k na yes->2k va maatum
# under sampling adhiga data irundha panna num



#pip install imbalanced_learn

from imblearn.over_sampling import SMOTE #(imb learn nu podanum like sklearn maari)
from collections import Counter # python la default ta va collections nu irukum adhu
        # la counter yes la evlo vval y la evlo val nu count pannaum

def apply_smote(X_train,y_train):
    print("Class Distribution before smote")
    print(Counter(y_train))


    smote=SMOTE(random_state=42)
    #smote la train data mattum dha kudukanum test kuduka koodadhu
    X_train,y_train=smote.fit_resample(X_train,y_train)

    print("Class Distribution after smote")
    print(Counter(y_train))

    return X_train,y_train

# main la model run pandardhu munnadhi kudukanum X_train y_train
# la vangunadhuku aprom
# tuning la X_train bal and y_train bal dha use pannanum
# adhulaum X_train y_train na dha maathanum x_test la irundha
# anga smote apply panna ve koodadhu
# for under_sample

# from imblearn.under_sampling import RandomUnderSampler
# from collections import Counter
#
#
# def apply_under_sampling(X_train, y_train):
#
#     print("Class Distribution before under sampling")
#     print(Counter(y_train))
#
#     under_sampler = RandomUnderSampler(random_state=42)
#
#     # Training data mattum dhaan kudukanum
#     X_train, y_train = under_sampler.fit_resample(X_train, y_train)
#
#     print("Class Distribution after under sampling")
#     print(Counter(y_train))
#
#     return X_train, y_train