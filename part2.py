import numpy as np 
from features import load_dataset, regression_data

'''
split_data divides dataset into training and testing sets.
80% of trials will be used for training and 20% of trials will be used for testing. 
'''
def split_data(X, y, groups, fraction=0.2, seed=440):
    # trial IDs
    unique_trials = np.unique(groups)

    # shuffle unique trial IDs
    random = np.random.default_rng(seed)
    shuffled_trials = random.permutation(unique_trials)

    # number of testing trials 
    test_size = int(len(unique_trials) * fraction)
    test_trials = shuffled_trials[:test_size]
    train_trials = shuffled_trials[test_size:]

    # Find which states belong to each group 
    train_indices = np.isin(groups, train_trials)
    test_indices = np.isin(groups, test_trials)

    # Create training and testing dataset
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test

'''
normalize_data helps standarize the features, it calculates mean and standard deviation using training dataset.
'''
def normalize_data(X_train, X_test):
    mean = np.mean(X_train, axis=0)
    std_dev = np.std(X_train, axis=0)
    std_dev[std_dev==0] = 1
    X_train_norm = (X_train - mean) / std_dev
    X_test_norm = (X_test - mean) / std_dev
    return X_train_norm, X_test_norm, mean, std_dev

'''
prepare_data loads collected epsisodes, extracts improved strategy states, and prepares the datasets. 
'''
def prepare_data():
    # Load collected episodes
    episodes = load_dataset()

    # Extract fearures
    X, y, groups = regression_data(episodes)

    print("Part 2 - Data Preparation")
    print("Total improved states:", len(X))
    print("Number of features:", X.shape[1])
    print("Average remaining moves:", np.mean(y))

    # Split into training and testing dataset
    X_train, X_test, y_train, y_test = split_data(X, y, groups)

    # Normalize features
    X_train, X_test, mean, std_dev = normalize_data(X_train, X_test) #This expect four valuses but the normalize_data returns only two. 

    print("\nTraining data")
    print("Training states:", len(X_train))

    print("\nTesting data")
    print("Testing states:", len(X_test))

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data()