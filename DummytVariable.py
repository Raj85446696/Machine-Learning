import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn import linear_model


data = {
    'Car Model': [
        'BMW X5','BMW X5','BMW X5','BMW X5','BMW X5',
        'Audi A5','Audi A5','Audi A5','Audi A5',
        'Mercedez','Mercedez','Mercedez','Mercedez'
    ],
    'Mileage': [
        69000,35000,57000,22500,46000,
        59000,52000,72000,91000,
        67000,83000,79000,59000
    ],
    'Sell Price($)': [
        18000,34000,26100,40000,31500,
        29400,32000,19300,12000,
        22000,20000,21000,33000
    ],
    'Age(yrs)': [
        6,3,5,2,4,
        5,5,6,8,
        6,7,7,5
    ]
}

df = pd.DataFrame(data)
dummy = pd.get_dummies(df['Car Model'])
merged = pd.concat([df,dummy],axis='columns')
final = merged.drop(['Car Model'],axis='columns')
X = final.drop('Sell Price($)',axis='columns')
y = final['Sell Price($)']


model = linear_model.LinearRegression()
model.fit(X,y)
predictedPrice = model.predict([[45000,4,0,0,1]])
print("Price of Mercedez benz that is 4 year old with mileage 45000 : ",predictedPrice)

predictedPrice = model.predict([[86000,7,1,0,0]])
print("Price of BMW that is 7 year old with mileage 86000 : ",predictedPrice)

print("Score of Model is :- ",model.score(X,y))
