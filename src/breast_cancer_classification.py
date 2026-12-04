#!/usr/bin/env python
# coding: utf-8

# In[2]:


pip install xgboost


# In[3]:


import pandas as pd
data=pd.read_csv('/Users/shivaniparab/Downloads/term_project/breast_cancer.csv')


# In[4]:


print(data)


# In[5]:


print(data['testing_d'].value_counts())


# In[6]:


data['testing_d'] = data['testing_d'].apply(lambda x: 1 if x == 4.0 else 0)  

print(data['testing_d'].value_counts())


# # KNN Classifier

# In[7]:


from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder


# Assuming 'testing_d' contains categorical labels (e.g., 'benign', 'malignant')
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(data['testing_d'])

# Features and target variable
X = data[['clump_thickness', 'uniformity_size', 'uniformity_shape', 'marginal_adhesion',
                 'single_epithelial_cell_size', 'bare_nuclei', 'bland_chromatin', 'normal_nucleoli', 'mitoses']]

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

k_values = [3, 5, 7, 9, 11]
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    accuracy = knn.score(X_train, y_train)
    accuracies.append(accuracy)

# Plotting
plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracies, marker='o', linestyle='-', color='b')
plt.title('KNN Classifier Accuracy for Different k Values')
plt.xlabel('k')
plt.ylabel('Accuracy on Training Data')
plt.xticks(k_values)
plt.grid(True)
plt.show()


# #Feature Importance Parameters

# In[8]:


from sklearn.metrics import accuracy_score

# Train KNN with optimal k=3 on training data
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Predict labels for training data using the trained model
train_predictions = knn.predict(X_train)

# Calculate accuracy
train_accuracy = accuracy_score(y_train, train_predictions)
print(f"Accuracy on training data using k=3: {train_accuracy:.4f}")


# In[10]:


# Predict labels for testing data using the trained model
test_predictions = knn.predict(X_test)

# Calculate accuracy for testing data
test_accuracy = accuracy_score(y_test, test_predictions)
print(f"Accuracy on testing data using k=3: {test_accuracy:.4f}")


# In[13]:


from sklearn.metrics import confusion_matrix


# Train KNN with k=3 on training data
knn_train = KNeighborsClassifier(n_neighbors=3)
knn_train.fit(X_train, y_train)

# Predict labels for training data using the model trained on testing data (k=3)
train_predictions_test_k3 = knn.predict(X_train)

# Compute confusion matrix
conf_matrix_train = confusion_matrix(y_train, train_predictions_test_k3)
print("Confusion Matrix for Training Data:")
print(conf_matrix_train)



# In[14]:


# Predict labels for testing data using the model trained on training data (k=3)
test_predictions_test_k3 = knn.predict(X_test)

# Compute confusion matrix for testing data
conf_matrix_test = confusion_matrix(y_test, test_predictions_test_k3)
print("Confusion Matrix for Testing Data:")
print(conf_matrix_test)


# In[15]:


from sklearn.metrics import precision_recall_fscore_support

# Calculate precision, recall, f1-score, and support for testing data
precision, recall, f1_score, support = precision_recall_fscore_support(y_test, test_predictions_test_k3)

# Print the results
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1_score)
print("Support:", support)


# # Logistic Regression:

# In[18]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Separating features and target variable
X = data.drop(columns=['testing_d'])
y = data['testing_d']

# Splitting the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initializing the Logistic Regression model
model = LogisticRegression(max_iter=10000)

# Training the model
model.fit(X_train, y_train)

# Predicting on the test set
predictions = model.predict(X_test)

# Evaluating the model
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy}")


# Classification report
print(classification_report(y_test, predictions))


# #Correlation matrix heatmap

# In[14]:


import seaborn as sns
import matplotlib.pyplot as plt


correlation_matrix = data.corr()  

# Plotting the heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix Heatmap')
plt.show()


# # Feature Importance Plot:

# In[20]:


# Extracting feature coefficients or importance scores
feature_importance = model.coef_[0]  
# Creating a bar plot for feature importance or coefficients
plt.figure(figsize=(10, 6))
plt.barh(X.columns, feature_importance)
plt.xlabel('Coefficient or Importance Score')
plt.ylabel('Features')
plt.title('Feature Importance or Coefficients from Logistic Regression Model')
plt.show()


# # Random Forest:

# In[28]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# Initialize the Random Forest Classifier
rf_classifier = RandomForestClassifier(random_state=42)


X = data.drop(columns=['testing_d'])  # Features without the target variable
y = data['testing_d']  # Target variable

# Splitting the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fitting the Random Forest Classifier on the training data
rf_classifier.fit(X_train, y_train)

# Making predictions on the test set
predictions = rf_classifier.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy}")

# Classification report
print(classification_report(y_test, predictions))

# Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
plt.show()


# #Feature Importance Plot

# In[29]:


import matplotlib.pyplot as plt

# Getting feature importances from the classifier
feature_importance = rf_classifier.feature_importances_

# Getting feature names/columns from the dataset
feature_names = X_test.columns

# Creating a bar plot for feature importances
plt.figure(figsize=(10, 6))
plt.barh(feature_names, feature_importance)
plt.xlabel('Feature Importance Score')
plt.ylabel('Features')
plt.title('Feature Importance from Random Forest Classifier')
plt.show()


# # SVM

# In[21]:


from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


X = data[['clump_thickness', 'uniformity_size', 'uniformity_shape', 'marginal_adhesion',
                 'single_epithelial_cell_size', 'bare_nuclei', 'bland_chromatin', 'normal_nucleoli', 'mitoses']]
y = data['testing_d']

# Splitting the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Creating and fitting the Linear SVM model
linear_svm = SVC(kernel='linear')
linear_svm.fit(X_train, y_train)

# Predicting labels for the testing data
y_pred = linear_svm.predict(X_test)

# Calculating accuracy on testing data
accuracy_testing = accuracy_score(y_test, y_pred)
print(f"Accuracy of Linear SVM on Testing Data: {accuracy_testing:.4f}")


# In[29]:


from sklearn.metrics import classification_report


# Predicting labels for the testing data
y_pred = linear_svm.predict(X_test)

# Calculating precision, recall, F1-score, and support
report = classification_report(y_test, y_pred)
print(report)


# #Feature Importance plot

# In[30]:


# Get the coefficients (weights) of the features
coefficients = linear_svm.coef_[0]

# Plotting feature importance
plt.figure(figsize=(10, 6))
plt.barh(X.columns, coefficients, color='skyblue')
plt.xlabel('Coefficient Magnitude')
plt.title('Feature Importance - Linear SVM')
plt.show()


# # Kernel SVM

# In[26]:


from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import matplotlib.pyplot as plt


X = data[['clump_thickness', 'uniformity_size', 'uniformity_shape', 'marginal_adhesion',
                 'single_epithelial_cell_size', 'bare_nuclei', 'bland_chromatin', 'normal_nucleoli', 'mitoses']]
y = data['testing_d']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Applying SVM with different values of C (regularization parameter)
C_values = [0.1, 1, 10, 100, 1000]  # Adjust these values as needed
accuracies_svm = []

for C in C_values:
    svm = SVC(C=C, kernel='rbf', random_state=42)
    svm.fit(X_train, y_train)
    accuracy = svm.score(X_train, y_train)
    accuracies_svm.append(accuracy)

# Plotting
plt.figure(figsize=(8, 5))
plt.plot(C_values, accuracies_svm, marker='o', linestyle='-', color='b')
plt.title('SVM Classifier Accuracy for Different C Values')
plt.xlabel('C')
plt.ylabel('Accuracy on Training Data')
plt.xscale('log')  # Using log scale for C values
plt.grid(True)
plt.show()


# #Performance measuring parameter

# In[23]:


from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import matplotlib.pyplot as plt


X = data[['clump_thickness', 'uniformity_size', 'uniformity_shape', 'marginal_adhesion',
          'single_epithelial_cell_size', 'bare_nuclei', 'bland_chromatin', 'normal_nucleoli', 'mitoses']]
y = data['testing_d']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Applying SVM with C=100 (best value)
best_C = 100
svm_best = SVC(C=best_C, kernel='rbf', random_state=42)
svm_best.fit(X_train, y_train)

# Calculating accuracy on testing data for the best C value
accuracy_testing = svm_best.score(X_test, y_test)


# In[24]:


from sklearn.metrics import classification_report

# Predicting labels for the testing data
y_pred = svm_best.predict(X_test)

# Generating the classification report
report = classification_report(y_test, y_pred)
print("Classification Report:")
print(report)


# # XG Boost 

# In[47]:


from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize XGBoost classifier
xgb_clf = XGBClassifier()

# Define a parameter grid for hyperparameter tuning
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.3],
    # Add more hyperparameters to tune
}

# Perform GridSearchCV for hyperparameter tuning
grid_search = GridSearchCV(estimator=xgb_clf, param_grid=param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

# Get the best hyperparameters
best_params = grid_search.best_params_

# Initialize XGBoost classifier with the best hyperparameters
best_xgb_clf = XGBClassifier(**best_params)

# Fit the model on the training data
best_xgb_clf.fit(X_train, y_train)

# Make predictions on the testing data
y_pred = best_xgb_clf.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy}')

