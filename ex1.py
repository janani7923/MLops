import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
 
# Set up MLflow experiment
mlflow.set_experiment("iris_classification")

#Load the iris dataset and split into train/test sets
iris=load_iris()
# print(iris) #loaded dataset
print(iris.data) # features
print("*****************")
print(iris.target) #target labels

#Let's split the data into training and testing sets
X_train, X_test ,y_train,y_test =  train_test_split(
    iris.data,
    iris.target,
    test_size=0.2,
    random_state=60
)
 
# print("X_train:", X_train)
# print("y_train:", y_train)
# print("X_test:", X_test)
# print("y_test:", y_test)  

#Start with Mlflow run
with mlflow.start_run():
    #trsin model
    model=LogisticRegression(max_iter=200)
    #fit the model
    model.fit(X_train,y_train)

    #Make prediction and calculate accuracy
    preds=model.predict(X_test)
    #preds are the predicted targets (0/1/2) for the test set

    #comparing predictions vs actual labels to find out accuracy
    acc = accuracy_score(y_test, preds)

    #Log to Mlflow
    mlflow.log_param("model-type", "logistic_regression")
    mlflow.log_metric("accuracy",acc)
    mlflow.sklearn.log_model(model,"model")

    # print(f"run logged to MLflow. Accuracy:{acc:.3f}")


