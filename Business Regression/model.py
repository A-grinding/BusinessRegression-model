from sklearn.linear_model import enet_path as en
from sklearn.linear_model import ElasticNetCV as encv
from sklearn.linear_model import LogisticRegressionCV as lrcv
from sklearn.preprocessing  import StandardScaler
from sklearn.model_selection import GridSearchCV
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_csv("churn_data.csv")
df["price_diff"] = np.random.randint(-50,51,len(df))
df['service_score'] = np.random.uniform(-1, 1, len(df))
df['referrals'] = np.random.randint(0, 6, len(df))
df['offers_accepted'] = np.random.randint(0, 2, len(df))
df['guidance_calls'] = np.random.randint(0, 11, len(df))
df['complaint_calls'] = np.random.randint(0, 11, len(df))
df['loyalty_score'] = np.random.randint(0,20, len(df))
df.replace(' ', 0, inplace = True )



print("New features added successfully")
print(df.columns)
from operator import index
model = encv(
    alphas=[0.001, 0.01, 0.1, 1, 2, 4, 10],
    l1_ratio=[0.1,0.3,0.5,0.7,0.9],
    cv=5
)

X = df.drop([
'CustomerID',
'Count',
'Country',
'State',
'City',
'Gender',
'Senior Citizen',
'Partner','Dependents','Multiple Lines','Internet Service','Streaming TV', 'Streaming Movies','Payment Method','Paperless Billing',
'Zip Code','Phone Service','Online Security', 'Online Backup', 'Device Protection','Tech Support','Contract',
'Lat Long',
'Latitude',
'Longitude',
'Churn Label',
'Churn Value',
'Churn Score',
'Churn Reason'
], axis=1)

Y = df['Churn Value']

new_model = lrcv(cv=6 , max_iter=2000)

X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.30)
model.fit(X_train, Y_train)
new_model.fit(X_train,Y_train)
cons = pd.Series(model.intercept_, index = ['Intercept'])
coef = pd.Series(model.coef_, index=X.columns)
print("Total features:", len(coef))
print("\nAll coefficients:\n", coef)
print(cons)