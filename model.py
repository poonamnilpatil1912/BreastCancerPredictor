import pandas as pd
import pickle

from pandas.core.interchange.from_dataframe import categorical_column_to_series
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("Breast_cancer_data.csv")
#print(df.head())

le = LabelEncoder()
categorical_columns = ["diagnosis"]
for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

X = df[["mean_radius", "mean_texture", "mean_perimeter", "mean_area", "mean_smoothness"]]
y = df["diagnosis"]

dtc_model = DecisionTreeClassifier(random_state=65)
dtc_model.fit(X, y)

#pred = dtc_model.predict([[9.173,13.86,59.2,260.9,0.07721]])
#print(pred)

model_file = open('dtc_trained_model.pkl', 'wb')
pickle.dump(dtc_model, model_file)
model_file.close()

