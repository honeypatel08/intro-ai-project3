import numpy as np 
from features import load_dataset, regression_data

'''
split_by_ship divides the dataset into training, validation, and testing sets. 
All states from the same trial stay in the same set. 
'''
def split_by_ship(X, y, groups, seed=440):
    unique_trials = np.unique(groups)
    random = np.random.default_rng(seed)
    shuffled_trials = random.permutation(unique_trials)

    total = len(unique_trials)
    train_size = int(0.70 * total)
    val_size = max(1, int(0.15 * total))

    if train_size + val_size >= total:
        train_size = total - 2
        val_size = 1

    train_trials = shuffled_trials[:train_size]
    val_trials = shuffled_trials[train_size:train_size + val_size]
    test_trials = shuffled_trials[train_size + val_size:]

    train_indices = np.isin(groups, train_trials)
    val_indices = np.isin(groups, val_trials)
    test_indices = np.isin(groups, test_trials)

    return(
        X[train_indices], X[val_indices], X[test_indices],
        y[train_indices], y[val_indices], y[test_indices]
    )

'''
normalize_data helps standarize the features using trainining data. 
The same mean and standard deviation are applied to validation and testing data. 
'''
def normalize_data(X_train, X_val, X_test):
    mean = np.mean(X_train, axis=0)
    std_dev = np.std(X_train, axis=0)
    std_dev[std_dev==0] = 1
    X_train_norm = (X_train - mean) / std_dev
    X_val_norm = (X_val - mean) / std_dev
    X_test_norm = (X_test - mean) / std_dev
    return X_train_norm, X_val_norm, X_test_norm, mean, std_dev

'''
prepare_data loads collected epsisodes and prepares training, validation, and testing datasets. 
'''
def prepare_data():
    # Load collected episodes
    episodes = load_dataset()

    # Extract fearures
    X, y, groups = regression_data(episodes)
    print("Number of unique trials:", len(np.unique(groups)))
    print("Unique trial IDs:", np.unique(groups))

    print("Part 2 - Data Preparation")
    print("Total improved states:", len(X))
    print("Number of features:", X.shape[1])
    print("Average remaining moves:", np.mean(y))

    # Split data by ship/trial
    X_train, X_val, X_test, y_train, y_val, y_test = split_by_ship(X, y, groups)

    # Normalize features
    X_train, X_val, X_test, mean, std_dev = normalize_data(X_train, X_val, X_test) 

    print("\nTraining data")
    print("Training states:", len(X_train))

    print("\nValidation data")
    print("Validation states:", len(X_val))

    print("\nTesting data")
    print("Testing states:", len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test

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

def linear_regression_normal(X_train, y_train):
    X = add_intercept(X_train)
    weights = np.linalg.lstsq(X, y_train, rcond=None)[0]
    return weights

def ridge_regression(X_train, y_train, penalty):
    X = add_intercept(X_train)
    matrix = X.T @ X
    identity = np.eye(matrix.shape[0])
    identity[0, 0] = 0
    matrix = matrix + penalty * identity
    weights = np.linalg.solve(matrix, X.T @ y_train)
    return weights 

def choose_ridge_penalty(X_train, y_train, X_val, y_val):
    penalties = [0.01, 0.1, 1, 10, 100]
    best_penalty = None
    best_rmse = float("inf")
    best_weights = None

    for penalty in penalties:
        weights = ridge_regression(X_train, y_train, penalty)
        predictions = predict(X_val, weights)
        rmse = np.sqrt(np.mean((y_val - predictions) ** 2))
        print("Penalty:", penalty, "Validation RMSE:", round(rmse, 4))
        if rmse < best_rmse:
            best_rmse = rmse
            best_penalty = penalty
            best_weights = weights
    print("\nBest penalty:", best_penalty)
    print("Best validation RMSE:", round(best_rmse, 4))
    return best_weights, best_penalty

'''
random_predictor samples values from the training labels. 
'''
def random_predictor(y_train, y_test, seed=440):
    random = np.random.default_rng(seed)
    predictions = random.choice(y_train, size=len(y_test), replace=True)
    return predictions 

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


def rmse(y_actual, y_predicted):
    return np.sqrt(np.mean((y_actual - y_predicted) ** 2))

def repeat_random_splits():
    dataset = load_dataset()
    X, y, groups = regression_data(dataset)

    seeds = [440, 441, 442, 443, 444]
    results = []

    for seed in seeds:
        print("\n")
        print(f"RANDOM SPLIT: SEED {seed}")
        # Split by ship, not by individual state
        (X_train, X_val, X_test, y_train, y_val, y_test) = split_by_ship(X, y, groups, seed=seed)

        # Normalize using training data only
        X_train, X_val, X_test, mean, std_dev = normalize_data(X_train, X_val, X_test)

        print(f"Training states: {len(y_train)}")
        print(f"Validation states: {len(y_val)}")
        print(f"Testing states: {len(y_test)}")

        # Train linear regression using all six features 
        weights = linear_regression_normal(X_train, y_train)

        predictions = predict(X_test, weights)
        score = rmse(y_test, predictions)
        results.append(score)
        print("\nTest RMSE: {score:.4f}")
    
    # Summarize results for all splits
    print("\nRepeated Split Summary")
    print(f"Average Test RMSE: {np.mean(results):.4f}")
    print(f"Standard Deviation: {np.std(results):.4f}")


if __name__ == "__main__":
    # Prepare training, validation and testing data 
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data()
    
    # Baseline Predictor 
    print("\nBaseline Predictor")
    baseline_predictions = baseline_predictor(y_train, y_test)
    evaluate_model(y_test, baseline_predictions)

    # Random Predictor 
    print("\nRandom Predictor")
    random_predictions = random_predictor(y_train, y_test)
    evaluate_model(y_test, random_predictions)

    # Linear Regression using gradient descent 
    print("\nLinear Regression - Gradient Descent")
    weights, losses = linear_regression(X_train, y_train, learning_rate=0.05, iterations=10000)
    # Predict remaining moves
    predictions = predict(X_test, weights)
    # Evaluate linear regression model
    evaluate_model(y_test, predictions)
    print("Initial training loss:", round(losses[0], 4))
    print("Final training loss:", round(losses[-1], 4))

    # Linear Regression using normal equations
    print("\nLinear Regression - Normal Equations")
    normal_weights = linear_regression_normal(X_train, y_train) 
    normal_predictions = predict(X_test, normal_weights)
    evaluate_model(y_test, normal_predictions)

    # Ridge regression
    print("\nRidge Regression")
    ridge_weights, best_penalty = choose_ridge_penalty(X_train, y_train, X_val, y_val)
    ridge_predictions = predict(X_test, ridge_weights)
    evaluate_model(y_test, ridge_predictions)

    print("\nLearned Weights:")
    feature_names = ["Intercept", "Maximum probability", "Entropy", "Possible locations", 
                     "Distance to highest probability", "Weighted average distance", "Nearby probability"]
    
    for name, weight in zip(feature_names, weights):
        print(name, ":", round(float(weight), 4))