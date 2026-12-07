
import numpy as np
from pathlib import Path


'''
load_dataset loads all the episodes collected from
the baseline and improved Type B strategies.
'''
def load_dataset():

    file_path = Path(__file__).parent / "data" / "episodes.npy"
    episodes = np.load(file_path, allow_pickle=True)

    return episodes


'''
extract_features extracts six meaningful features
from the current state of the LocatorBot.

1. Maximum probability
2. Location uncertainty
3. Number of possible locations
4. Distance to highest probability location
5. Probability-weighted average distance
6. Probability mass in neighboring cells
'''
def extract_features(state):

    probabilities = state["probabilities"]
    locator_bot = state["location"]

    row, col = locator_bot

    # Feature 1: Maximum probability
    max_probability = np.max(probabilities)

    # Feature 2: Location uncertainty (higher when probability is spread across more cells)
    positive_probs = probabilities[probabilities > 0]
    location_uncertainty = -np.sum(positive_probs * np.log(positive_probs))

    # Feature 3: Number of possible locations
    possible_locations = np.count_nonzero(probabilities)

    # Feature 4: Distance to highest probability location
    max_cells = np.argwhere(probabilities == max_probability)

    max_distance = min(
        np.sqrt((r - row)**2 + (c - col)**2)
        for r, c in max_cells
    )

    # Feature 5: Probability-weighted average distance
    weighted_distance = 0

    for r in range(probabilities.shape[0]):
        for c in range(probabilities.shape[1]):

            distance = np.sqrt((r - row)**2 + (c - col)**2)

            weighted_distance += probabilities[r][c] * distance

    # Feature 6: Probability mass in neighboring cells
    nearby_probability = 0

    neighbors = [
        (row - 1, col), (row + 1, col),
        (row, col - 1), (row, col + 1)
    ]

    for r, c in neighbors:

        if (0 <= r < probabilities.shape[0] and
            0 <= c < probabilities.shape[1]):

            nearby_probability += probabilities[r][c]

    return np.array([
        max_probability, location_uncertainty,
        possible_locations, max_distance,
        weighted_distance, nearby_probability
    ], dtype=np.float32)


'''
classification_data prepares the dataset for Question 1.

Label 0 = Professor's baseline strategy
Label 1 = Our improved probability-distance strategy

X = Extracted features
y = Strategy labels
groups = Trial IDs
'''
def classification_data(episodes):

    X = []
    y = []
    groups = []

    for episode in episodes:

        if episode["strategy"] == "baseline":
            label = 0

        elif episode["strategy"] == "improved":
            label = 1

        else:
            raise ValueError("Invalid strategy")

        for state in episode["States"]:

            features = extract_features(state)

            X.append(features)
            y.append(label)
            groups.append(episode["trial_id"])

    return (
        np.array(X, dtype=np.float32),
        np.array(y),
        np.array(groups)
    )


'''
regression_data prepares the dataset for Question 2.

Only states from our improved strategy are used.

X = Extracted features
y = Actual remaining moves
groups = Trial IDs
'''
def regression_data(episodes):

    X = []
    y = []
    groups = []

    for episode in episodes:

        if episode["strategy"] != "improved":
            continue

        for state in episode["States"]:

            features = extract_features(state)

            X.append(features)
            y.append(state["moves_remaining"])
            groups.append(episode["trial_id"])

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        np.array(groups)
    )


if __name__ == "__main__":

    episodes = load_dataset()

    print("Total episodes:", len(episodes))

    # Debugging: Verify the episode dictionary keys
    if len(episodes) == 0:
        raise ValueError("Dataset is empty")

    print("Episode keys:", episodes[0].keys())

    # Question 1
    X1, y1, groups1 = classification_data(episodes)

    print("\nQuestion 1 - Classification")
    print("Total states:", len(X1))
    print("Feature matrix shape:", X1.shape)
    print("Baseline states:", np.sum(y1 == 0))
    print("Improved states:", np.sum(y1 == 1))

    # Question 2
    X2, y2, groups2 = regression_data(episodes)

    print("\nQuestion 2 - Regression")
    print("Total improved states:", len(X2))
    print("Feature matrix shape:", X2.shape)

    if len(X2) > 0:

        print("Average remaining moves:", np.mean(y2))

        print("\nDebug: Feature")

        feature_names = [
            "Maximum probability",
            "Location uncertainty",
            "Possible locations",
            "Distance to highest probability",
            "Weighted average distance",
            "Nearby probability"
        ]

        for name, value in zip(feature_names, X2[0]):
            print(name, ":", round(float(value), 4))

        print("Remaining moves:", y2[0])

    else:
        print("No improved states were collected")

    print("\nFeature Extraction Completed")
