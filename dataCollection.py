
import random
import numpy as np
from pathlib import Path

from project2 import ( generate_ship, all_open_cells, initial_TypeB_KB,typeB_detector, update_typeB_KB, typeB_target, improved_typeB_target, move_toward_target )

D = 20
ALPHA = 0.2
NUM_TRIALS = 100
SEED = 440


'''
record_state is used to record the current state of the LocatorBot during an episode.
1. Convert the ship layout into a NumPy matrix.
2. Convert the Knowledge Base into a probability matrix.
3. Record the current LocatorBot position.
4. Record the number of movement actions taken so far.

Blocked cells P(block) is 0. 
'''
def record_state(ship, KB, locator_bot, moves):

    size = len(ship)
    probabilities = np.zeros((size, size), dtype=np.float32)
    # Add probabilities from the Knowledge Base
    for cell, probability in KB.items():
        row, col = cell
        probabilities[row][col] = probability

    return {
        "map": np.array(ship, dtype=np.uint8), "probabilities": probabilities,
        "location": locator_bot, "moves_so_far": moves
    }

'''
generate_episode simulates one Type B episode either the professor's baseline strategy or our improved strategy 1 based on the given strategy parameter.
Start with: Initialize the probability distribution.
2. Perform the Type B detector action.
3. Update the Knowledge Base using Bayes rule.
4. Record the current state before movement.
5. Select the target using the given strategy.
6. Move one step toward the target using BFS.
7. Repeat until the LostBot is found.
8. Calculate the remaining moves for each recorded state with total cost = Moves + 0.5 * Detections
'''
def generate_episode(ship, locator_bot, lost_bot, alpha, strategy):

    if strategy not in ("baseline", "improved"):
        raise ValueError("Invalid Type B strategy")

    KB = initial_TypeB_KB(ship)

    moves = 0
    detections = 0
    states = []

    while True:
        current = typeB_detector(locator_bot, lost_bot, alpha)
        detections += 1

        if current == "found":
            break
        KB = update_typeB_KB(KB, locator_bot, current, alpha)

        current_state = record_state( ship, KB, locator_bot, moves)
        states.append(current_state)

        if strategy == "baseline": target = typeB_target(KB, locator_bot)

        elif strategy == "improved": target = improved_typeB_target(KB, locator_bot)

        next_cell = move_toward_target( ship, locator_bot, target )

        if next_cell != locator_bot:
            locator_bot = next_cell
            moves += 1

    for state in states:
        state["moves_remaining"] = ( moves - state["moves_so_far"])
    total_cost = moves + 0.5 * detections

    return {
        "strategy": strategy, "Total Moves": moves, "Total Detections": detections,
        "Total Cost": total_cost, "Episode Length": len(states), "States": states
    }


'''
generate_set generates multiple episodes for the baseline and improved Type B strategies.
1. Generate one random ship for each trial.
2. Randomly select LocatorBot and LostBot positions.
3. Run the professor's baseline strategy and our improved probability-distance strategy on same ship set-up. 
4. Store both episodes with the same trial ID.
A different random ship is generated for each trial but the size of the ship remains the same.
'''
def generate_set(size, alpha, num_trials, seed):

    random.seed(seed)
    episodes = []
    for trial in range(num_trials):
        ship = generate_ship(size)
        open_cells = all_open_cells(ship)
        locator_bot, lost_bot = random.sample(open_cells, 2)

        print(f"\nTrial {trial + 1}/{num_trials}")
        print("Ship size:", size, "x", size)
        print("Open cells:", len(open_cells))
        print("LocatorBot position:", locator_bot)
        print("LostBot position:", lost_bot)

        baseline_episode = generate_episode( ship, locator_bot, lost_bot, alpha, strategy="baseline" )

        baseline_episode["trial_id"] = trial
        baseline_episode["start"] = locator_bot
        baseline_episode["lost_bot"] = lost_bot

        episodes.append(baseline_episode)

        print("\nTYPE B Baseline")
        print("Moves:", baseline_episode["Total Moves"])
        print("Detections:", baseline_episode["Total Detections"])
        print("Cost:", baseline_episode["Total Cost"])
        print("States:", baseline_episode["Episode Length"])

        improved_episode = generate_episode( ship, locator_bot, lost_bot, alpha, strategy="improved")
        improved_episode["trial_id"] = trial
        improved_episode["start"] = locator_bot
        improved_episode["lost_bot"] = lost_bot
        episodes.append(improved_episode)

        print("\nTYPE B Improved Strategy 1- Probability Distance")
        print("Moves:", improved_episode["Total Moves"])
        print("Detections:", improved_episode["Total Detections"])
        print("Cost:", improved_episode["Total Cost"])
        print("States:", improved_episode["Episode Length"])
    return episodes


'''
save_dataset saves all  episodes into a NumPy file. 
'''
def save_dataset(episodes):

    data_folder = Path(__file__).parent / "data"
    data_folder.mkdir(exist_ok=True)

    file_path = data_folder / "episodes.npy"
    np.save(file_path, episodes, allow_pickle=True)

    print("\nDataset Saved to:", file_path.resolve())

'''
print summary displays the total number of episodes and states collected for each strategy.
'''
def print_dataset_summary(episodes):

    baseline_episodes = 0
    improved_episodes = 0

    baseline_states = 0
    improved_states = 0

    for episode in episodes:

        if episode["strategy"] == "baseline":
            baseline_episodes += 1
            baseline_states += episode["episode_length"]

        elif episode["strategy"] == "improved":
            improved_episodes += 1
            improved_states += episode["episode_length"]

    print("\nData Collection Summary")
    print("Ship size:", D, "x", D)
    print("Alpha:", ALPHA)
    print("Number of trials:", NUM_TRIALS)

    print("\nBaseline episodes:", baseline_episodes)
    print("Baseline states:", baseline_states)

    print("\nImproved episodes:", improved_episodes)
    print("Improved states:", improved_states)

    print("\nTotal episodes:", len(episodes))
    print("Total states:", baseline_states + improved_states)


if __name__ == "__main__":

    episodes = generate_set(
        D, ALPHA, NUM_TRIALS, SEED
    )
    # Display data collection results
    # print_dataset_summary(episodes)
    # Save the collected dataset
    save_dataset(episodes)
