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
    X_train, X_test, mean, std_dev = normalize_data(X_train, X_test) 

    print("\nTraining data")
    print("Training states:", len(X_train))

    print("\nTesting data")
    print("Testing states:", len(X_test))

    return X_train, X_test, y_train, y_test
'''
baseline_predictor predicts the same number of remaining moves for every state.
The prediction is the average remaining moves from training dataset.
'''
def baseline_predictor(y_train, y_test):
    # Average remaining moves calculated from training data
    avg_moves = np.mean(y_train)
    predictions = np.full(len(y_test), avg_moves)
    return predictions

'''
add_intercept allows linear regression model tp learn the intercept weight w0.
'''
def add_intercept(X):
    ones = np.ones((X.shape[0], 1))
    return np.column_stack((ones, X))

'''
linear_regression trains model using batch gradient descent.
'''
def linear_regression(X_train, y_train, learning_rate=0.05, iterations=10000):
    # Add intercept column
    X = add_intercept(X_train)
    # Number of training
    N = len(y_train)
    # Initialize all weights to zero
    weights = np.zeros(X.shape[1])
    # Loss values to monitor training
    losses = []

    for iteration in range(iterations):
        # Calcualte predictions and prediction error
        predictions = X @ weights
        errors = predictions - y_train
        loss = np.mean(errors ** 2)
        losses.append(loss)
        # Print loss
        if iteration % 1000 == 0:
            print("Iteration:", iteration, "Loss:", round(loss, 4))
        # Calculate gradient
        gradient = (X.T @ errors) / N
        # Update weights 
        weights = weights - learning_rate * gradient
    return weights, losses

'''
predict uses learned weights to predict remaining moves for new states
'''
def predict(X, weights):
    X = add_intercept(X)
    predictions = X @ weights 
    return predictions 

'''
evaluate_model measures the prediction accuracy using Mean Absolute Error, Root Mean Squared Error, and R-squared. 
'''
def evaluate_model(y_actual, y_predicted):
    # Mean Absolute Error
    mae = np.mean(np.abs(y_actual - y_predicted))
    # Root Mean Squared Error
    rmse = np.sqrt(np.mean((y_actual - y_predicted) ** 2))
    # R-squared
    residual_sum_squares = np.sum((y_actual - y_predicted) ** 2)
    total_sum_squares = np.sum((y_actual - np.mean(y_actual)) ** 2)
    if total_sum_squares == 0:
        r_squared = 0
    else:
        r_squared = 1 - (residual_sum_squares / total_sum_squares)
    print("Mean Absolute Error:", round(mae, 4))
    print("Root Mean Squared Error:", round(rmse, 4))
    print("R-squared:", round(r_squared, 4))
    return mae, rmse, r_squared

if __name__ == "__main__":
    # Prepare training and testing data 
    X_train, X_test, y_train, y_test = prepare_data()
    
    # Baseline Predictor Model
    print("\nBaseline Predictor")
    baseline_predictions = baseline_predictor(y_train, y_test)
    evaluate_model(y_test, baseline_predictions)

    # Linear Regression Model
    print("\nLinear Regression")
    weights, losses = linear_regression(X_train, y_train, learning_rate=0.05, iterations=10000)
    # Predict remaining moves
    regression_predictions = predict(X_test, weights)
    # Evaluate linear regression model
    evaluate_model(y_test, regression_predictions)
    print("\nLearned Weights:")
    feature_names = ["Intercept", "Maximum probability", "Entropy", "Possible locations", 
                     "Distance to highest probability", "Weighted average distance", "Nearby probability"]
    
    for name, weight in zip(feature_names, weights):
        print(name, ":", round(float(weight), 4))
    
    print("\nInitial training loss:", round(losses[0], 4))
    print("Final training loss:", round(losses[-1], 4))

    print("\nActual vs Predicted Moves")

    for actual, predicted in zip(y_test[:10], regression_predictions[:10]):
        print("Actual:", round(float(actual), 2), "Predicted:", round(float(predicted), 2))