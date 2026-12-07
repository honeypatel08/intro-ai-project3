import numpy as np
import random
import math
import matplotlib.pyplot as plt

from pathlib import Path

from project2 import (
    OPEN, generate_ship, all_open_cells, initial_TypeB_KB, typeB_detector, update_typeB_KB, improved_typeB_target, move_toward_target
)

from features import extract_features
from part2 import (
    prepare_data, linear_regression_normal, predict
)

D = 20
ALPHA = 0.2
NUM_TRIALS = 100
SEED = 900
MAX_MOVES = 2000

BASE_FOLDER = Path(__file__).parent
GRAPH_FOLDER = BASE_FOLDER / "graphs"

'''
train_linear_model prepares the Part 2 data and trains the linear regression model using normal equation.
It also returns training mean and statmdard deviation to normalize new states in the same way. 
'''
def train_linear_model():
    print("\nTraining Linear Regression Model")
    (X_train, X_val, X_test, y_train, y_val, y_test, mean, std_dev) = prepare_data()
    # Train linear regression using the normal equation
    weights = linear_regression_normal(X_train, y_train)
    # Check model performance on test set 
    test_predictions = predict(X_test, weights)
    test_rmse = np.sqrt(np.mean((y_test - test_predictions) ** 2))
    print("Linear Regression Test RMSE:", round(test_rmse, 4))
    return weights, mean, std_dev


'''
get_neighbors returns all valid neighboring OPEN cells that the LocatorBot can move to.
'''
def get_neighbors(ship, locator_bot):
    row, col = locator_bot
    candidates = [
        (row - 1, col), (row + 1, col),
        (row, col - 1), (row, col + 1)
    ]
    neighbors = []

    for r, c in candidates:
        if 0 <= r < len(ship) and 0 <= c < len(ship[0]):
            if ship[r][c] == OPEN:
                neighbors.append((r, c))

    return neighbors


'''
predict_remaining_moves creates a state, extracts its six features, normalizes the features using the Part 2 training data,
and uses linear regression to predict the remaining moves. 
'''
def predict_remaining_moves( ship, KB, locator_bot, model_info):
    weights, mean, std_dev = model_info

    probabilities = np.zeros( (len(ship), len(ship[0])), dtype=np.float64 )

    for cell, probability in KB.items():
        r, c = cell
        probabilities[r, c] = probability
    
    state = {
        "map": np.array(ship, dtype=np.uint8), "probabilities": probabilities, "location": locator_bot
    }
    
    features = extract_features(state)
    features = (features - mean) / std_dev
    features = features.reshape(1, -1)

    prediction = predict(features, weights)
    return max(0.0, float(prediction[0]))


'''
evaluate_move calculates the expected remaining moves if the LocatorBot moves to a candidate cell.
The detector can return:
1. Found: the LostBot is at the candidate cell. 
2. Ping: the detector detects the LostBot nearby. 
3. No Ping: the detector doesn't detect LostBot. 
Each possible outcome is weighted by its probability.
'''
def evaluate_move( ship, KB, candidate, alpha, model_info ):
    found_probability = KB.get(candidate, 0.0)

    ping_probability = 0.0
    no_ping_probability = 0.0

    for cell, probability in KB.items():
        if cell == candidate:
            continue

        distance = math.dist(candidate, cell)
        ping_likelihood = math.exp( -alpha * (distance - 1) )
        ping_probability += ( probability * ping_likelihood )
        no_ping_probability += ( probability * (1 - ping_likelihood) )

    expected_after_ping = 0.0
    expected_after_no_ping = 0.0

    if ping_probability > 0:
        ping_KB_update = update_typeB_KB( KB, candidate, "ping", alpha )
        expected_after_ping = predict_remaining_moves( ship, ping_KB_update, candidate, model_info )

    if no_ping_probability > 0:
        no_ping_KB_update = update_typeB_KB( KB, candidate, "no ping", alpha )
        expected_after_no_ping = predict_remaining_moves( ship, no_ping_KB_update, candidate, model_info )

    expected_moves = ( 1.0 + ping_probability * expected_after_ping + no_ping_probability * expected_after_no_ping )

    return expected_moves

'''
pick_next_best_move evaluates all valid neighboring cells. 
It compares the model guided action with the action that the original improved strategy would select.
The model guided strategy chooses the cell with lowest predicted expected remaining moves. 
'''
def pick_next_best_move( ship, KB, locator_bot, alpha, model_info, action_stats):
    neighbors = get_neighbors(ship, locator_bot)
    if not neighbors:
        return None
    # Find action selected by the original improved strategy
    target = improved_typeB_target(KB, locator_bot)
    original_moves = move_toward_target(ship, locator_bot, target)

    best_move = None 
    best_score = float("inf")

    for candidate in neighbors:
        score = evaluate_move( ship, KB, candidate, alpha, model_info )
        if score < best_score:
            best_score = score
            best_move = candidate

    action_stats["total"] += 1
    if best_move != original_moves:
        action_stats["different"] += 1
    return best_move


'''
bonus_strategy runs the model-guided LocatorBot.
Instead of selecting a target using probability-distance strategy, it evaluates possible next movements using linear regression. 
'''
def bonus_strategy( ship, locator_bot, lost_bot, alpha, model_info, action_stats):
    KB = initial_TypeB_KB(ship)
    moves = 0
    detections = 0

    while True:
        observation = typeB_detector( locator_bot, lost_bot, alpha )
        detections += 1

        if observation == "found":
            break
        if moves >= MAX_MOVES:
            return moves, detections, False
        # Update knowledge base using detector observation
        KB = update_typeB_KB( KB, locator_bot, observation, alpha )
        next_cell = pick_next_best_move( ship, KB, locator_bot, alpha, model_info, action_stats )

        if next_cell is None:
            return moves, detections, False

        locator_bot = next_cell
        moves += 1

    return moves, detections, True


'''
original_strategy runs our original improved probability-distance strategy with the same move limit used by the bonus strategy.
'''
def original_strategy( ship, locator_bot, lost_bot, alpha ):
    KB = initial_TypeB_KB(ship)
    moves = 0
    detections = 0

    while True:
        observation = typeB_detector( locator_bot, lost_bot, alpha )
        detections += 1
        if observation == "found":
            break
        if moves >= MAX_MOVES:
            return moves, detections, False
        KB = update_typeB_KB( KB, locator_bot, observation, alpha )
        target = improved_typeB_target( KB, locator_bot )
        next_cell = move_toward_target( ship, locator_bot, target )

        if next_cell == locator_bot:
            return moves, detections, False

        locator_bot = next_cell
        moves += 1

    return moves, detections, True


'''
compare_strategies compares the original improved strategy and the linear regression model guided strategy. 
Both strategies use the same ship layout and starting positions for each trial.
The detector random seed is also reset before each strategy to make comparison fairer.
'''
def compare_strategies(model_info):
    original_moves = []
    bonus_moves = []

    original_success = 0
    bonus_success = 0

    action_stats = {"different": 0, "total": 0}

    print("\nStrategy Comparison")
    print("Ship Size:", D)
    print("Alpha:", ALPHA)
    print("Number of Trials:", NUM_TRIALS)

    for trial in range(NUM_TRIALS):
        print("\nTrial:", trial + 1, "/", NUM_TRIALS)
        random.seed(SEED + trial)
        ship = generate_ship(D)
        open_cells = all_open_cells(ship)

        locator_bot, lost_bot = random.sample( open_cells, 2 )
        detector_seed = SEED + 10000 + trial 
        random.seed(detector_seed)
        moves, detections, found = original_strategy( ship, locator_bot, lost_bot, ALPHA )
        original_moves.append( moves if found else MAX_MOVES )

        if found:
            original_success += 1

        print("Original Strategy Moves:", moves)
        print("Original Strategy Found:", found)

        # Run model guided strategy on same ship
        random.seed(detector_seed)

        moves, detections, found = bonus_strategy( ship, locator_bot, lost_bot, ALPHA, model_info, action_stats)

        bonus_moves.append( moves if found else MAX_MOVES )

        if found:
            bonus_success += 1

        print("Linear Model-Guided Moves:", moves)
        print("Linear Model-Guided Found:", found)

    # Calculate average capped/penalized moves
    original_average = np.mean(original_moves)
    bonus_average = np.mean(bonus_moves)

    improvement = ( (original_average - bonus_average) / original_average ) * 100

    # Calculate how often model selects different action
    if action_stats["total"] > 0:
        different_action_percentage = ( action_stats["different"] / action_stats["total"] ) * 100 
    else:
        different_action_percentage = 0.0

    print("\nFinal Bonus Results")
    print( "Original Average Moves:", round(original_average, 2) )
    print( "Linear Model-Guided Average Moves:", round(bonus_average, 2) )
    print( "Original Success Rate:", original_success / NUM_TRIALS * 100, "%" )
    print( "Linear Model-Guided Success Rate:", bonus_success / NUM_TRIALS * 100, "%" )
    print( "Percentage Reduction in Average Capped moves:", round(improvement, 2), "%" )
    print("\nAction Comparison")
    print("Total Decisions:", action_stats["total"])
    print("Different Actions Selected:", action_stats["different"])
    print("Percentage of Decisions with Different Actions:", round(different_action_percentage, 2), "%")

    return original_moves, bonus_moves


'''
generate_graph generates a bar graph comparing the average capped/penalized moves for both strategies.
'''
def generate_graph(original_moves, bonus_moves):
    GRAPH_FOLDER.mkdir( parents=True, exist_ok=True )
    strategies = [ "Original Improved", "Linear Model-Guided" ]
    averages = [ np.mean(original_moves), np.mean(bonus_moves) ]

    plt.figure(figsize=(8, 6))

    bars = plt.bar( strategies, averages, color=["steelblue", "orange"] )

    for bar, average in zip(bars, averages):
        plt.text(  bar.get_x() + bar.get_width() / 2,  bar.get_height(),  f"{average:.2f}",  ha="center",  va="bottom" )

    plt.ylabel("Average Capped/Penalized Moves")
    plt.xlabel("Strategies")
    plt.title("Bonus - Linear Regression Strategy Comparison")
    plt.tight_layout()

    output_path = GRAPH_FOLDER / "bonus_linear_comparison.png"

    plt.savefig(output_path)
    plt.close()

    print("\nGraph saved:", output_path)


if __name__ == "__main__":

    # Train linear regression 
    model_info = train_linear_model()
    original_moves, bonus_moves = compare_strategies( model_info)
    generate_graph(original_moves, bonus_moves)