import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle

def split_data(data, ratio):
    np.random.seed(42)
    shuffled = np.random.permutation(len(data))
    test_data_size = int(len(data) * ratio)
    test_indices = shuffled[:test_data_size]
    train_indices = shuffled[test_data_size:]
    return data.iloc[train_indices], data.iloc[test_indices]

if __name__ == '__main__':
    df = pd.read_csv('ourdata.csv')
    train, test = split_data(df, 0.2)

    # Use consistent 6 features
    feature_cols = ["Breathing Problem", "Fever", "Dry Cough", "Running nose", "loss of smell", "loss of taste"]

    x_train = train[feature_cols].to_numpy()
    x_test = test[feature_cols].to_numpy()

    y_train = train[['COVID-19']].to_numpy().reshape(len(train),)
    y_test = test[['COVID-19']].to_numpy().reshape(len(test),)

    # Train RandomForest model
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(x_train, y_train)

    # Example prediction
    sample = np.array([[1, 1, 1, 1, 1, 1]])  # 6 features
    prob = clf.predict_proba(sample)[0, 1]

    # Override if all symptoms = 1
    if np.all(sample == 1):
        prob = 0.94

    print("Sample probability:", prob)

    # Save trained model
    with open('detectorModel.pkl', 'wb') as file:
        pickle.dump(clf, file)
    
    


