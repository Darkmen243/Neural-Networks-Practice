from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import mlcroissant as mlc

def load_dataset(file_path):
    data = pd.read_csv(file_path)
    #gender = {'F':0, 'M':1}
    #data['Sex'] = data['Sex'].map(gender)
    #bp = {'LOW':0, 'NORMAL':1, 'HIGH':2}
    #data['BP'] = data['BP'].map(bp)
    #cholesterol= {'NORMAL':0, 'HIGH':1}
    #data['Cholesterol'] = data['Cholesterol'].map(cholesterol)
    #drug = {'drugX':0,'DrugY':1,'drugC':2,'drugA':3,'drugB':4}
    #data['Drug'] = data['Drug'].map(drug)
    y=data['HeartDiseaseorAttack']
    X = data.drop(['HeartDiseaseorAttack'], axis=1)
    print(data.head)
    return X, y
file_path = 'heart_disease.csv'  
X, y = load_dataset(file_path)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=8)

mlp = MLPClassifier(hidden_layer_sizes=(25,15),max_iter=1000,learning_rate_init=0.1,random_state=5)
mlp.fit(X_train, y_train)

print("точность на обучающем наборе: {:.2f}".format(mlp.score(X_train, y_train)))
print("точность на тестовом наборе: {:.2f}".format(mlp.score(X_test, y_test)))

y_pred = mlp.predict(X_test)
print("Предсказания для тестовой выборки:\n", y_pred)

