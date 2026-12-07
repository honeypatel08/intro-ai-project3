import numpy as np 
from features import load_dataset, regression_data
import torch
import torch.nn as nn
import torch.optim as optim
import copy 

import matplotlib.pyplot as plt
from pathlib import Path

GRAPH_FOLDER = Path(__file__).parent / "graphs"

'''
split_by_trials divides the dataset into training, validation, and testing sets. 
All states from the same trial stay in the same set. 
'''
def split_by_trial(X, y, groups, seed=440):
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
    X_train, X_val, X_test, y_train, y_val, y_test = split_by_trial(X, y, groups)

    # Normalize features
    X_train, X_val, X_test, mean, std_dev = normalize_data(X_train, X_val, X_test) 

    print("\nTraining data")
    print("Training states:", len(X_train))

    print("\nValidation data")
    print("Validation states:", len(X_val))

    print("\nTesting data")
    print("Testing states:", len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test,  mean, std_dev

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

'''
NeuralNetwork creates a neural network to predict moves remaining. It uses six input features, one hiddem layer and one output.
'''
class NeuralNetwork(nn.Module):
    def __init__(self, hidden_size=8):
        super(NeuralNetwork, self).__init__()
        self.layer_1 = nn.Linear(in_features=6, out_features=hidden_size, bias=True)
        self.layer_2 = nn.Linear(in_features=hidden_size, out_features=1, bias=True)

    def forward(self, input_tensor):
        hidden_features = self.layer_1(input_tensor)
        hidden_features = torch.nn.Tanh()(hidden_features)
        prediction = self.layer_2(hidden_features)
        return prediction 
    
'''
train_neural_network trains the neural network using training data.
The validation data is used to select best version of the model.
'''
def train_neural_network(X_train, y_train, X_val, y_val, hidden_size=8, epochs=500):
    # Convert to PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

    # Normalize target values using training data
    y_mean = y_train_tensor.mean()
    y_std = y_train_tensor.std()
    y_train_scaled = (y_train_tensor - y_mean) / y_std
    y_val_scaled = (y_val_tensor - y_mean) / y_std

    torch.manual_seed(440)
    # Create neural network
    model = NeuralNetwork(hidden_size)

    # Mean squared error for regression
    loss_function = nn.MSELoss()

    # Adam optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Save model with lowest validation loss
    best_val_loss = float("inf")
    best_model = None
    patience = 50
    epochs_without_improvement = 0

    for epoch in range(epochs):
        # Training
        model.train()
        predictions = model(X_train_tensor)
        loss = loss_function(predictions, y_train_scaled)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_predictions = model(X_val_tensor)
            val_loss = loss_function(val_predictions, y_val_scaled)
        
        # Save best model
        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_model = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Stop if validation loss stops improving 
        if epochs_without_improvement >= patience:
            break

        if epoch % 50 == 0:
            print("Epoch:", epoch,
                  "Training Loss:", round(loss.item(), 4),
                  "Validation Loss:", round(val_loss.item(), 4))
    # Model with best validation performance
    model.load_state_dict(best_model)
    return model, y_mean.item(), y_std.item()

'''
neural_network_predict uses the trained network to predict moves remaining for new states.
'''
def neural_network_predict(model, X, y_mean, y_std):
    X_tensor = torch.tensor(X, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        predictions = model(X_tensor)
    # Convert predictions back to original move units
    predictions = predictions.numpy().flatten()
    predictions = predictions * y_std + y_mean
    return predictions

def repeat_random_splits():
    dataset = load_dataset()
    X, y, groups = regression_data(dataset)

    seeds = [440, 441, 442, 443, 444]
    results = []

    for seed in seeds:
        print("\n")
        print(f"RANDOM SPLIT: SEED {seed}")
        # Split by ship, not by individual state
        (X_train, X_val, X_test, y_train, y_val, y_test) = split_by_trial(X, y, groups, seed=seed)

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
        print(f"\nTest RMSE: {score:.4f}")
    
    # Summarize results for all splits
    print("\nRepeated Split Summary")
    print(f"Average Test RMSE: {np.mean(results):.4f}")
    print(f"Standard Deviation: {np.std(results):.4f}")

    return seeds, results

def compare_hidden_size(X_train, y_train, X_val, y_val):
    hidden_sizes = [4, 8, 16]
    best_size = None 
    best_rmse = float("inf")

    for size in hidden_sizes:
        print("\nHidden Layer Size:", size)
        model, y_mean, y_std = train_neural_network(X_train, y_train, X_val, y_val, hidden_size=size, epochs=500)
        predictions = neural_network_predict(model, X_val, y_mean, y_std)
        score = rmse(y_val, predictions)
        print("Validation RMSE:", round(score, 4))
        if score < best_rmse:
            best_rmse = score
            best_size = size

    print("\nBest hidden layer size:", best_size)
    print("Best validation RMSE:", round(best_rmse, 4))
    return best_size

'''
graph_model_comparison compares the MAE and RMSE of all prediction models.
'''
def graph_model_comparison(model_names, model_results):
    GRAPH_FOLDER.mkdir(parents=True, exist_ok=True)

    mae_values = []
    rmse_values = []

    for result in model_results:
        mae_values.append(result[0])
        rmse_values.append(result[1])

    positions = np.arange(len(model_names))
    width = 0.35

    plt.figure(figsize=(12, 6))

    plt.bar(positions - width/2, mae_values, width, label="MAE", color="steelblue")

    plt.bar(positions + width/2, rmse_values, width, label="RMSE", color="orange")

    plt.xticks(positions, model_names, rotation=15)
    plt.xlabel("Prediction Models")
    plt.ylabel("Prediction Error (Moves)")
    plt.title("Part 2 - Model Performance Comparison")
    plt.legend()
    plt.tight_layout()

    output_path = GRAPH_FOLDER / "part2_model_comparison.png"
    plt.savefig(output_path)
    plt.close()

    print("Graph1 saved:", output_path)

'''
graph_r_squared compares the R-squared values of all prediction models.
'''
def graph_r_squared(model_names, model_results):
    GRAPH_FOLDER.mkdir(parents=True, exist_ok=True)

    r_squared_values = []

    for result in model_results:
        r_squared_values.append(result[2])

    plt.figure(figsize=(12, 6))

    bars = plt.bar(model_names, r_squared_values,
                   color="steelblue")

    for bar, value in zip(bars, r_squared_values):
        plt.text(
            bar.get_x() + bar.get_width()/2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom" if value >= 0 else "top"
        )

    plt.axhline(y=0, color="black", linewidth=1)
    plt.xticks(rotation=15)
    plt.xlabel("Prediction Models")
    plt.ylabel("R-squared")
    plt.title("Part 2 - R-squared Comparison")
    plt.margins(y=0.15)
    plt.tight_layout()

    output_path = GRAPH_FOLDER / "part2_r_squared.png"
    plt.savefig(output_path)
    plt.close()

    print("Graph2 saved:", output_path)

'''
graph_actual_vs_predicted compares the actual remaining moves with the predicted remaining moves.
'''
def graph_actual_vs_predicted(y_actual, y_predicted, model_name):
    GRAPH_FOLDER.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))

    plt.scatter(y_actual, y_predicted,
                alpha=0.3, color="steelblue",
                label="Predictions")

    minimum = min(np.min(y_actual), np.min(y_predicted))
    maximum = max(np.max(y_actual), np.max(y_predicted))

    # Perfect prediction reference line
    plt.plot([minimum, maximum],
             [minimum, maximum],
             color="red",
             linestyle="--",
             label="Perfect Prediction")

    plt.xlabel("Actual Remaining Moves")
    plt.ylabel("Predicted Remaining Moves")
    plt.title("Part 2 - Actual vs. Predicted Moves\n" + model_name)
    plt.legend()
    plt.tight_layout()

    output_path = GRAPH_FOLDER / "part2_actual_vs_predicted.png"
    plt.savefig(output_path)
    plt.close()

    print("Graph3 saved:", output_path)

'''
graph_random_splits compares the test RMSE across different random dataset splits.
'''
def graph_random_splits(seeds, results):
    GRAPH_FOLDER.mkdir(parents=True, exist_ok=True)

    seed_labels = []

    for seed in seeds:
        seed_labels.append(str(seed))

    average_rmse = np.mean(results)

    plt.figure(figsize=(8, 6))

    bars = plt.bar(seed_labels, results,
                   color="steelblue")

    for bar, value in zip(bars, results):
        plt.text( bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom" )

    plt.axhline( y=average_rmse, color="red", linestyle="--", label=f"Average RMSE: {average_rmse:.2f}")

    plt.xlabel("Random Seed")
    plt.ylabel("Test RMSE (Moves)")
    plt.title("Part 2 - Repeated Random Splits")
    plt.legend()
    plt.margins(y=0.15)
    plt.tight_layout()

    output_path = GRAPH_FOLDER / "part2_random_splits.png"
    plt.savefig(output_path)
    plt.close()

    print("Graph4 saved:", output_path)

'''
graph_training_loss shows how the linear regression training loss changes during gradient descent.
'''
def graph_training_loss(losses):
    GRAPH_FOLDER.mkdir(parents=True, exist_ok=True)

    iterations = np.arange(1, len(losses) + 1)

    plt.figure(figsize=(8, 6))

    plt.plot(iterations, losses, color="steelblue", label="Training Loss")

    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error")
    plt.title("Part 2 - Linear Regression Training Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = GRAPH_FOLDER / "part2_training_loss.png"
    plt.savefig(output_path)
    plt.close()

    print("Graph4 saved:", output_path)

'''
graph_feature_weights displays the learned weights of the six features used by linear regression.
'''
def graph_feature_weights(weights):
    GRAPH_FOLDER.mkdir(parents=True, exist_ok=True)

    feature_names = [
        "Maximum Probability",
        "Location Uncertainty",
        "Possible Locations",
        "Distance to Highest Probability",
        "Weighted Average Distance",
        "Nearby Probability"
    ]

    # Exclude the intercept
    feature_weights = weights[1:]

    colors = []

    for weight in feature_weights:
        if weight >= 0:
            colors.append("steelblue")
        else:
            colors.append("orange")

    plt.figure(figsize=(10, 6))

    plt.barh(feature_names, feature_weights, color=colors)

    plt.axvline(x=0, color="black", linewidth=1)
    plt.xlabel("Learned Weight")
    plt.ylabel("Features")
    plt.title("Part 2 - Linear Regression Feature Weights")
    plt.tight_layout()

    output_path = GRAPH_FOLDER / "part2_feature_weights.png"
    plt.savefig(output_path)
    plt.close()

    print("Graph4 saved:", output_path)



if __name__ == "__main__":
    # Prepare training, validation and testing data 
    X_train, X_val, X_test, y_train, y_val, y_test, mean, std_dev = prepare_data()
    
    # Baseline Predictor 
    print("\nBaseline Predictor")
    baseline_predictions = baseline_predictor(y_train, y_test)
    baseline_results = evaluate_model(y_test, baseline_predictions)

    # Random Predictor 
    print("\nRandom Predictor")
    random_predictions = random_predictor(y_train, y_test)
    random_results = evaluate_model(y_test, random_predictions)

    # Linear Regression using gradient descent 
    print("\nLinear Regression - Gradient Descent")
    weights, losses = linear_regression(X_train, y_train, learning_rate=0.05, iterations=10000)
    # Predict remaining moves
    predictions = predict(X_test, weights)
    # Evaluate linear regression model
    linear_results = evaluate_model(y_test, predictions)
    print("Initial training loss:", round(losses[0], 4))
    print("Final training loss:", round(losses[-1], 4))

    # Linear Regression using normal equations
    print("\nLinear Regression - Normal Equations")
    normal_weights = linear_regression_normal(X_train, y_train) 
    normal_predictions = predict(X_test, normal_weights)
    normal_results = evaluate_model(y_test, normal_predictions)

    # Ridge regression
    print("\nRidge Regression")
    ridge_weights, best_penalty = choose_ridge_penalty(X_train, y_train, X_val, y_val)
    ridge_predictions = predict(X_test, ridge_weights)
    ridge_results = evaluate_model(y_test, ridge_predictions)

    # Repeated Random Splits 
    print("\nRepeated Random Splits")
    seeds, split_results = repeat_random_splits()

    # Neural Network
    print("\nNeural Network")
    best_size = compare_hidden_size(X_train, y_train, X_val, y_val)
    nn_model, y_mean, y_std = train_neural_network(X_train, y_train, X_val, y_val, hidden_size=best_size, epochs=500)
    # Predict remaining moves on test data
    nn_predictions = neural_network_predict(nn_model, X_test, y_mean, y_std)
    # Evaluate neural network 
    print("\nNeural Network Test Results")
    nn_results = evaluate_model(y_test, nn_predictions)
    torch.save({
        "model_state": nn_model.state_dict(),
        "hidden_size": best_size,
        "mean": mean.tolist(),
        "std_dev": std_dev.tolist(),
        "y_mean": y_mean,
        "y_std": y_std
    }, Path(__file__).parent / "trained_model.pth")



    print("\nLearned Weights:")
    feature_names = ["Intercept", "Maximum probability", "Location uncertainty", "Possible locations", 
                     "Distance to highest probability", "Weighted average distance", "Nearby probability"]
    
    for name, weight in zip(feature_names, weights):
        print(name, ":", round(float(weight), 4))

    # Generate Part 2 Graphs
    print("\nGenerating Part 2 Graphs")
    model_names = [ "Baseline", "Random", "Linear GD", "Linear LS", "Ridge", "Neural Network"]
    model_results = [ baseline_results, random_results, linear_results, normal_results, ridge_results, nn_results]
    graph_model_comparison(model_names, model_results)
    graph_r_squared(model_names, model_results)
    graph_actual_vs_predicted( y_test, normal_predictions, "Linear Regression - Least Squares")
    graph_random_splits(seeds, split_results)
    graph_training_loss(losses)
    graph_feature_weights(normal_weights)

    print("\nDebug: Part 2 graphs Saved")

