import math
import random
from collections import deque 

D = 10
BLOCKED = 0
OPEN = 1

'''
Project 1 - Find all adjacent cells (up, down, left, right).
'''
def find_neighbors(cell, ship):
    r = cell[0]
    c = cell[1]
    neighbors = []

    if r - 1 >= 0:
        neighbors.append((r - 1, c))

    if r + 1 < len(ship):
        neighbors.append((r + 1, c))

    if c - 1 >= 0:
        neighbors.append((r, c - 1))

    if c + 1 < len(ship[r]):
        neighbors.append((r, c + 1))

    return neighbors

'''
Project 1 - Find blocked cells that have exactly one open neighbor.
'''
def find_candidates(ship):
    candidates = []

    for row in range(len(ship)):
        for column in range(len(ship[row])):
            curr = (row, column)

            if ship[row][column] == BLOCKED:
                count_open = 0

                neighbors = find_neighbors(curr, ship)

                for neighbor in neighbors:
                    r, c = neighbor
                    if ship[r][c] == OPEN:
                        count_open += 1

                if count_open == 1:
                    candidates.append(curr)

    return candidates

'''
Project 1 - Find open cells with exactly one open neighbor.
'''
def find_dead_ends(ship):
    dead_ends = []

    for row in range(len(ship)):
        for column in range(len(ship[row])):
            curr = (row, column)

            if ship[row][column] == OPEN:
                count_open = 0

                neighbors = find_neighbors(curr, ship)

                for neighbor in neighbors:
                    r, c = neighbor
                    if ship[r][c] == OPEN:
                        count_open += 1

                if count_open == 1:
                    dead_ends.append(curr)

    return dead_ends

'''
Project 1 - Generate a random ship with open and blocked cells.
'''
def generate_ship(size=None):

    D = size if size is not None else globals()["D"]

    if not isinstance(D, int) or isinstance(D, bool) or D < 3:
        raise ValueError("Ship size must be an integer of at least 3.")

    ship = [[BLOCKED for _ in range(D)] for _ in range(D)]
    random_row = random.randint(1, D - 2)
    random_column = random.randint(1, D - 2)
    ship[random_row][random_column] = OPEN

    candidates = find_candidates(ship)
    while candidates:
        choose = random.choice(candidates)
        ship[choose[0]][choose[1]] = OPEN
        candidates = find_candidates(ship)

    dead_ends = find_dead_ends(ship)
    initial_dead_ends = len(dead_ends)
    target = initial_dead_ends / 2

    while len(find_dead_ends(ship)) > target:
        dead_ends = find_dead_ends(ship)
        eligible_dead_ends = []

        for dead_end in dead_ends:
            neighbors = find_neighbors(dead_end, ship)

            for row, col in neighbors:
                if ship[row][col] == BLOCKED:
                    eligible_dead_ends.append(dead_end)
                    break
        
        if not eligible_dead_ends:
            break

        chosen_dead_end = random.choice(eligible_dead_ends)
        neighbors = find_neighbors(chosen_dead_end, ship)

        blocked_neighbors = []

        for row, col in neighbors:
            if ship[row][col] == BLOCKED:
                blocked_neighbors.append((row, col))

        chosen_cell = random.choice(blocked_neighbors)
        ship[chosen_cell[0]][chosen_cell[1]] = OPEN

    return ship


'''
Project 1 - Display the ship grid.
'''
def display_ship(ship):
    for row in ship:
        print(*row)


'''
Return all open cells in the ship.
'''
def all_open_cells(ship):
    open_cells = []

    for row in range(len(ship)):
        for column in range(len(ship[row])):
            curr = (row, column)

            if ship[row][column] == OPEN:
                open_cells.append(curr)

    return open_cells

'''
Project 1 - Find Shortest Path using BFS 
find_shortest_path function implements a BFS algorithm to find the shortest path from the bot to the button, ignoring specified cells.
Using a inbuild data structure libray in this case, the deque from the collections module is used to implement the BFS queue efficiently.
BFS in this function: 
    1. Initialize the BFS queue with the starting cell (bot) and mark it as visited.
    2. Dequeue a cell from the queue and check if it is the goal (button). If so, reconstruct the path and return it.
    3. Explore all valid neighbors of the current cell that are not in the ignore set and have not been visited.
    4. Enqueue unvisited neighbors, mark them as visited, and record their predecessor for path reconstruction.
    5. Repeat until the queue is empty or the goal is reached. If no path is found, return None.
'''
def find_shortest_path(bot, button, ignore_cells, ship):
    fringe = deque([bot])
    closed_set = {bot}
    prev = {} 

    while fringe:
        curr = fringe.popleft()
        
        if curr == button:
            path = []
            while curr != bot:
                path.append(curr)
                curr = prev[curr]
            path.append(bot)
            path.reverse()
            return path

        neighbors = find_neighbors(curr, ship)
        for neighbor in neighbors:
            row, col = neighbor
            if (ship[row][col] == OPEN and neighbor not in ignore_cells):
                if neighbor not in closed_set: 
                    fringe.append(neighbor)
                    closed_set.add(neighbor)
                    prev[neighbor] = curr
    return None 

'''
Project 2 - Initialize the ship, LocatorBot, LostBot, and Knowledge Base (KB)
'''
def initialize_bots(D):
    ship = generate_ship(D)
    open_cells = all_open_cells(ship)

    # NOTE: We Place Our LocatorBot Randomly and LostBot is also Randomly
    locator_bot, lost_bot = random.sample(open_cells, 2)

    # initial KB: we know for sure All OPEN cells are possible LostBot locations can be hence we add to KB
    KB = set(open_cells)
    return ship, locator_bot, lost_bot, KB

''' 
Function typeA_detector to simulate the Type A detector using k as input for range.
    1. check if LocatorBot and LostBot are in the same cell, If are in the same cell, return FOUND
    2. check if LostBot is within the detector's square range, If is within range, return PING, otherwise, return NO PING
'''
def typeA_detector(locator, lost, k):
    if locator == lost:
        return "FOUND"
    if max(abs(locator[0] - lost[0]), abs(locator[1] - lost[1])) <= k:
        return "PING"
    return "NO PING"

'''
Function typeA_update_kb to update the Knowledge Base (KB) based on the detector's result.
    1. If found, update KB to its exact location
    2. It checks which cells in the knowledge base are within a distance of k from the locator.
    3. If PING, it keeps only the cells within range k, excluding the locator's position.
    5. If NO PING, it removes all cells within range k from the knowledge base.
This allows us to use updated knowledge base (KB) as "information" to decide which cells to scan next.
'''
def typeA_update_kb(kb, locator, observation, k):
    if observation == "FOUND":
        return {locator}
    inside = {cell for cell in kb if max(abs(cell[0] - locator[0]), abs(cell[1] - locator[1])) <= k}
    if observation == "PING":
        return inside - {locator} 
    if observation == "NO PING":
        return kb - inside
    raise ValueError("Unknown detector result")

'''
This function uses BFS to find the shortest paths from the starting position to all reachable open cells in the ship. 
    1. It starts at the given position and uses a queue to explore OPEN neighboring cells.
    2. For each neighbor, it checks if the cell is open and has not been visited before.
    3. If the neighbor is valid, it saves the path to that cell and adds it to the queue
    4. The function returns a LIST containing all reachable positions and their shortest paths from the start.
'''
def bfs_paths(ship, start):
    paths = {start: [start]}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for neighbor in find_neighbors(current, ship):
            r, c = neighbor
            if ship[r][c] == OPEN and neighbor not in paths:
                paths[neighbor] = paths[current] + [neighbor]
                queue.append(neighbor)
    return paths

''' 
Function typeA_baseline: is the implementation of the Type A baseline strategy as pdf mentions. 
This function chooses the nearest possible location from the knowledge base (kb).
    1. Find the shortest paths from the locator to all reachable open cells in the ship.
    2. It calculates the shortest distance to any possible location in the knowledge base.
    3. If multiple locations have the same shortest distance, it randomly chooses one of them.
    4. The function returns the chosen location and the list of shortest paths.
'''
def typeA_baseline(ship, locator, kb, range):
    paths = bfs_paths(ship, locator)
    nearest = min(len(paths[cell]) - 1 for cell in kb)
    tied = sorted(cell for cell in kb if len(paths[cell]) - 1 == nearest)
    return range.choice(tied), paths

'''
Function typeA_improved is the implementation of the improved Type A strategy. It chooses the best next location to run detector. 
    It uses BFS to find the shortest paths from the locator to all reachable open cells in the ship.
    If only one possible remains in the knowledge base (kb), it goes directly to that location.
    For each reachable position, it counts how many possible lost bot can be detected are inside and outside detector range k.
    Score(p) = min(inside, outside) / (distance + 0.5)
    It calculates a score based on the information gained and the travel distance, choosing the position with the highest score.
    If no position provides useful information, it falls back to the baseline strategy.
    If multiple positions have the same highest score, it chooses the position closest to a possible lost bot location.
    If there is still a tie, it randomly selects one of them.
The function returns the chosen position and the List of shortest paths.
'''
def typeA_improved(ship, locator, kb, k, range):
    paths = bfs_paths(ship, locator)
    if len(kb) == 1:
        return next(iter(kb)), paths

    best_score = -1.0
    tied = []
    for position, path in paths.items():
        inside = sum(max(abs(position[0] - cell[0]), abs(position[1] - cell[1])) <= k for cell in kb)
        outside = len(kb) - inside
        score = min(inside, outside) / (len(path) - 1 + 0.5)
        if score > best_score + 1e-12:
            best_score, tied = score, [position]
        elif abs(score - best_score) <= 1e-12:
            tied.append(position)

    if best_score <= 0: 
        return typeA_baseline(ship, locator, kb, range)

    def distance_to_kb(position):
        candidate_paths = bfs_paths(ship, position)
        return min(len(candidate_paths[cell]) - 1 for cell in kb)

    min_distance = min(distance_to_kb(p) for p in tied)
    tied = sorted(p for p in tied if distance_to_kb(p) == min_distance)
    return range.choice(tied), paths

'''
Function typeA_improved_v2 is very similar to typeA_improved, but it uses a stronger movement penalty in the scoring function. 
    New Score(p) = min(inside, outside) / (distance + 0.5)**2 everything is same as typeA_improved function 
'''
def typeA_improved_v2(ship, locator, kb, k, range):
    paths = bfs_paths(ship, locator)

    if len(kb) == 1:
        return next(iter(kb)), paths

    best_score = -1.0
    tied = []
    for position, path in paths.items():
        if position == locator:
            continue
        distance = len(path) - 1

        inside = sum(max(abs(position[0] - cell[0]), abs(position[1] - cell[1])) <= k for cell in kb )
        outside = len(kb) - inside

        score = min(inside, outside) / (distance + 0.5)**2

        if score > best_score + 1e-12:
            best_score = score
            tied = [position]

        elif abs(score - best_score) <= 1e-12:
            tied.append(position)
    if best_score <= 0:
        return typeA_baseline(ship, locator, kb, range)

    possible_targets = [p for p in tied if p in kb]

    if possible_targets:
        tied = possible_targets
    shortest = min(len(paths[p]) for p in tied)
    tied = [p for p in tied if len(paths[p]) == shortest]

    return range.choice(sorted(tied)), paths

'''
Function typeA_improved_free is very similar to typeA_improved, but it assumes free movement, so the scoring function only considers information gain.
    New Score(p) = min(inside, outside) everything is same as typeA_improved function
'''
def typeA_improved_free(ship, locator, kb, k, range):
    paths = bfs_paths(ship, locator)

    if len(kb) == 1:
        return next(iter(kb)), paths

    best_score = -1
    tied = []
    for position in paths:
        if position == locator:
            continue
        inside = sum( max(abs(position[0] - cell[0]), abs(position[1] - cell[1])) <= k for cell in kb )

        outside = len(kb) - inside
        score = min(inside, outside)

        if score > best_score:
            best_score = score
            tied = [position]

        elif score == best_score:
            tied.append(position)

    if best_score <= 0:
        return typeA_baseline(ship, locator, kb, range)

    possible_targets = [p for p in tied if p in kb]
    if possible_targets:
        tied = possible_targets
    shortest = min(len(paths[p]) for p in tied)
    tied = [p for p in tied if len(paths[p]) == shortest]

    return range.choice(sorted(tied)), paths

'''
Function run_typeA runs the Type A simulation to find the LostBot using the selected strategy: baseline, improved, or improved_v2.
1. It starts with all open cells as possible LostBot locations and updates the KB after each detector observation.
2. The baseline strategy moves one cell at a time, while the improved strategies travel to their selected scanning locations.
3. The simulation continues until the LostBot is found. 

    Total Cost = Moves + 0.5 * Detections
The function returns the total moves, detections, cost, and route taken to find the LostBot.
'''
def run_typeA(ship, start, lost, k, strategy, seed=0):
    if not isinstance(k, int) or k < 0:
        raise ValueError("k must be a nonnegative integer")

    if strategy not in ("baseline", "improved", "improved_v2"):
        raise ValueError("Invalid Type A strategy")

    range = random.Random(seed)
    locator = start
    kb = set(all_open_cells(ship))

    moves = 0
    detectors = 0
    route = [locator]

    while True:
        observation = typeA_detector(locator, lost, k)
        detectors += 1

        if observation == "FOUND":
            return {
                "moves": moves,
                "detections": detectors,
                "cost": moves + 0.5 * detectors,
                "route": route
            }

        kb = typeA_update_kb(kb, locator, observation, k)

        if not kb:
            raise RuntimeError("KB became empty")

        if strategy == "baseline":
            target, paths = typeA_baseline( ship, locator, kb, range)
            next_steps = paths[target][1:2]
        elif strategy == "improved":
            target, paths = typeA_improved(ship, locator, kb, k, range)
            next_steps = paths[target][1:]
        elif strategy == "improved_v2":
            target, paths = typeA_improved_v2( ship, locator, kb, k, range)
            next_steps = paths[target][1:]
        if not next_steps:
            raise RuntimeError("No valid next movement")

        for cell in next_steps:
            locator = cell
            route.append(cell)
            moves += 1

'''
Function run_typeA_free is similar to run_typeA, but movement is free.

    Total Cost = 0.5 * Detections
The function returns the total moves, detections, cost, and route taken to find the LostBot.
'''
def run_typeA_free(ship, start, lost, k, strategy, seed=0):
    if not isinstance(k, int) or k < 0:
        raise ValueError("k must be a nonnegative integer")

    valid = ("baseline", "improved", "improved_v2", "improved_free")
    if strategy not in valid:
        raise ValueError("Invalid free-movement strategy")

    range = random.Random(seed)
    locator = start
    kb = set(all_open_cells(ship))

    moves = 0
    detectors = 0
    route = [locator]

    while True:
        observation = typeA_detector(locator, lost, k)
        detectors += 1

        if observation == "FOUND":
            return {
                "moves": moves,
                "detections": detectors,
                "cost": 0.5 * detectors,
                "route": route
            }
        kb = typeA_update_kb(kb, locator, observation, k)

        if not kb:
            raise RuntimeError("KB became empty")

        if strategy == "baseline":
            target, paths = typeA_baseline(
                ship, locator, kb, range
            )
            next_steps = paths[target][1:2]
        elif strategy == "improved":
            target, paths = typeA_improved(
                ship, locator, kb, k, range
            )
            next_steps = paths[target][1:]
        elif strategy == "improved_v2":
            target, paths = typeA_improved_v2(
                ship, locator, kb, k, range
            )
            next_steps = paths[target][1:]
        elif strategy == "improved_free":
            target, paths = typeA_improved_free(
                ship, locator, kb, k, range
            )
            next_steps = paths[target][1:]

        if not next_steps:
            raise RuntimeError("No valid next movement")

        for cell in next_steps:
            locator = cell
            route.append(cell)
            moves += 1

'''
Function initial_TypeB_KB initializes the Type B Knowledge Base (KB)
1. Find all OPEN cells in the ship.
2. Each open cell is assigned an equal probability of containing LostBot. 
3. Blocked cells are not included, as the LostBot can't occupy them.
4. Probability of each cell is 1/(num of open cells)
All probabilities sum to 1. 
'''
def initial_TypeB_KB(ship):
    open_cells = all_open_cells(ship)
    if not open_cells:
        raise ValueError("Ship has no open cells.")
    KB = {}
    probability = 1 / len(open_cells)
    for cell in open_cells:
        KB[cell] = probability
    return KB

'''
Function euclidean_distance calculates the distance between two cells in ship.
It is used by the Type B detetctor and target selection strategies. 
'''
def euclidean_distance(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

'''
Function validate_alpha checks whether alpha is a valid detector parameter, as it must be a positive number.
Alpha controls how quickly the Type B detector's ping probability decreases as the distance between LocatorBot and LostBot increases.
'''
def validate_alpha(alpha):
    if not isinstance(alpha, (int, float)) or alpha <= 0:
        raise ValueError("Alpha must be a positive number.")


'''
Function typeB_detector simulates the Type B detector.
1. If the LocatorBot and LostBot are in same cell, return "found".
2. Otherwise, calculate the Euclidean distance.
3. Calculate the probability of receiving a ping: P(ping) = exp(-alpha * (distance -1))
4. Return "ping" if random number is less than ping probability.
6. Otherwise, returns "no ping".
'''
def typeB_detector(locator_bot, lost_bot, alpha):
    validate_alpha(alpha)
    # LocatorBot reaches LostBot
    if locator_bot == lost_bot:
        return "found"
    
    dist = euclidean_distance(locator_bot, lost_bot)

    ping_prob = math.exp(-alpha * (dist - 1))

    if random.random() < ping_prob:
        return "ping"
    
    return "no ping"

'''
Function update_typeB_KB updates the Type B Knowledge Base using Bayes' rule.
1. Go through every possible LostBot location in current KB.
2. If cell is the LocatorBot's current location, assign probability 0 to it, since detector didn't return "found".
3. Calculate probablity of observed result ("ping" or "no ping") for each remaining cell. 
4. Multiply each cell's prior probability by likelihood of observation. 
5. Add all updated probability together. 
6. Divide each value by total to normalize the probabilities. 
The function returns updates KB, which has probability distributions based on detector observation. 
'''
def update_typeB_KB(KB, locator_bot, z, alpha):
    validate_alpha(alpha)
    updated_KB = {}

    for cell, prior in KB.items():
        # LostBot is not at Locatorbot's current cell
        if cell == locator_bot:
            updated_KB[cell] = 0.0
            continue

        dist = euclidean_distance(locator_bot, cell)
        ping_prob = math.exp(-alpha * (dist -1))

        if z == "ping":
            likelihood = ping_prob
        elif z == "no ping":
            likelihood = 1 - ping_prob
        else:
            raise ValueError("Invalid detector observation, should be ping or no ping.")
        
        updated_KB[cell] = prior * likelihood
    
    total = sum(updated_KB.values())
    if total == 0:
        raise ValueError("Observation has zero probability under the current KB.")
    
    for cell in updated_KB:
        updated_KB[cell] = updated_KB[cell] / total

    return updated_KB

'''
Function typeB_target implements the baseline Type B target selection strategy.
1. Find the highest probability in the current Knowledge Base (KB).
2. Identify all cells that have this highest probability.
3. Calculate the Euclidean distance from the LocatorBot to each candidate.
4. Select the candidate with the smallest distance.
5. If multiple candidates have the same probability and distance, randomly select one of them.
Baseline strategy prioritizes the most likely LostBot location and uses distance to break ties. 
'''
def typeB_target(KB, locator_bot):
    # Find the highest probability
    highest_prob = max(KB.values())

    # Find all cells with the highest probability
    candidates = []

    for cell in KB:
        if highest_prob - KB[cell] < 1e-12:
            candidates.append(cell)
    
    # Find the minimum distance among cells 
    closest_dist = float("inf")

    for cell in candidates:
        dist = euclidean_distance(locator_bot, cell)
        if dist < closest_dist:
            closest_dist = dist

    closest_candidates = []
    for cell in candidates:
        dist = euclidean_distance(locator_bot, cell)
        if dist == closest_dist:
            closest_candidates.append(cell)
    
    # If there's any remaining ties between highest probability, break it randomly
    return random.choice(closest_candidates)

'''
Function improved_typeB_target implements an improved Type B probability-distance target selection strategy.
1. Consider every possible LostBot location in the KB.
2. Calculate the Euclidean distance from the LocatorBot to each cell.
3. Calculate target score: Score(p) = P(LostBot = p) / (1 + distance(p))
4. Select the cell with the highest score.
5. If multiple cells have the same score, randomly select one.
This strategy combines probability and distance into one score. 
A cell with a higher probability is preferred, but a cell that is farther away receives a lower score.
This improved strategy function is used by the run_improved_typeB function.  
'''
def improved_typeB_target(KB, locator_bot):
    best_score = -1
    candidates = []

    for cell in KB:
        prob = KB[cell]
        dist = euclidean_distance(locator_bot, cell)
        score = prob / (1 + dist)

        if score > best_score:
            best_score = score
            candidates = [cell]
        
        elif abs(score - best_score) < 1e-12:
            candidates.append(cell)

    return random.choice(candidates)

'''
Function expected_cost_typeB_target implements target selection for the improved Type B expected-cost strategy.
1. Select the top_k cells with highest probabilities as candidate targets.
2. For each candidate, use BFS to estimate the shortest travel distance.
3. Calculate cost of reaching and checking candidate.
4. Estimate remaining search cost if LostBot is not at that candidate.
5. Combine the initial cost and the estimated remaining cost: 
    Expected Cost = Cost to Candidate + Probability Candidate is Incorrect * Expected Remaining Cost
6. Choose the candidate with the smallest estimated expected cost.
This strategy considers the possible future cost of searching after an incorrect target, rather than only considering probability and distance.
The function is used by run_expected_cost_typeB. The result is an estimate of expected cost.
'''
def expected_cost_typeB_target(KB, locator_bot, ship, top_k=8):
    # Consider most likely cells as candidate targets.
    candidates = [cell for cell in KB 
                  if KB[cell] > 0 and cell != locator_bot]
    candidates = sorted(candidates, key=lambda cell: KB[cell], reverse=True)[:top_k]
    best_target = None
    best_expected_cost = float("inf")

    for target in candidates:
        target_prob = KB[target]
        # Shortest path from LocatorBot to this candidate.
        path_to_target = find_shortest_path(locator_bot, target, set(), ship)
        if path_to_target is None:
            continue
        distance_to_target = len(path_to_target) - 1
        cost_to_target = 1.5 * distance_to_target

        # If LostBot is not at this candidate, estimate remaining cost by considering other possible cells.
        remaining_prob = 1.0 - target_prob 
        expected_remaining_cost = 0.0
        if remaining_prob > 1e-12:
            for other_cell, other_prob in KB.items():
                if other_cell == target or other_prob == 0:
                    continue
                path_to_other = find_shortest_path(target, other_cell, set(), ship)
                if path_to_other is None:
                    continue
                distance_to_other = len(path_to_other) - 1

                # Estimated cost to move toward and check other possible location.
                other_cost = 1.5 * distance_to_other
                expected_remaining_cost += (other_prob * other_cost)

            expected_remaining_cost /= remaining_prob
        
        expected_cost = (cost_to_target + remaining_prob * expected_remaining_cost)
        if expected_cost < best_expected_cost:
            best_expected_cost = expected_cost
            best_target = target
        
    if best_target is None:
        raise ValueError("No reachable candidate target found.")
    return best_target


'''
Function move_toward_target moves the LocatorBot one step toward a target.
1. If the LocatorBot is already at the target, return its current position.
2. Use BFS to find the shortest path to the target.
3. BFS only traverses OPEN cells, avoiding BLOCKED cells.
4. If no path exists, raise an error.
5. Otherwise, return the next cell along the shortest path.
The function returns only the next movement position, not the entire path.
'''
def move_toward_target(ship, start, target):
    # No movement needed if already at the target
    if start == target:
        return start 
    # No cells is ignored for Type B baseline movement
    ignore_cells = set()
    path = find_shortest_path(start, target, ignore_cells, ship)
    if path is None:
        raise ValueError("Target is not reachable.")
    # Next cell in the shortest path
    return path[1]

'''
Function run_typeB_baseline simulates the baseline Type B search strategy.
1. Initialize a uniform probability distribution over all open cells.
2. Run the Type B detector at the LocatorBot's current position.
3. If the LostBot is found, terminate the simulation.
4. Otherwise, update the KB using Bayes' rule based on the detector result.
5. Select the most likely LostBot location using typeB_target.
6. Move one step toward the selected target using BFS.
7. Repeat until the LostBot is found.
    Total Cost = Movement Actions + 0.5 * Detector Actions
The function returns the total cost, movement actions, and detector actions.
'''
def run_typeB_baseline(ship, locator_bot, lost_bot, alpha):
    KB = initial_TypeB_KB(ship)
    move_actions = 0
    detect_actions = 0

    while True:
        # Perform detector action 
        z = typeB_detector(locator_bot, lost_bot, alpha)
        detect_actions += 1
        
        if z == "found":
            break

        # Update the probability distribution 
        KB = update_typeB_KB(KB, locator_bot, z, alpha)

        # Choose most likely LostBot location
        target = typeB_target(KB, locator_bot)

        # Find next cell along the shortest path
        next_cell = move_toward_target(ship, locator_bot, target)

        if next_cell != locator_bot:
             # Move one step
            locator_bot = next_cell
            move_actions += 1

    total_cost = move_actions + 0.5 * detect_actions

    return total_cost, move_actions, detect_actions

'''
Function run_improved_typeB simulates the improved Type B probability-distance strategy.
1. Initialize a uniform probability distribution over all open cells.
2. Run the Type B detector and update the KB using Bayes' rule.
3. Select the next target using improved_typeB_target.
4. The target score is: Score(p) = P(LostBot = p) / (1 + distance(p))
5. Move one step toward the selected target using BFS.
6. Repeat until the LostBot is found.
This strategy considers both the probability of a cell containing the LostBot and the distance to that cell.
    Total Cost = Movement Actions + 0.5 * Detector Actions
The function returns the total cost, movement actions, and detector actions.
'''
def run_improved_typeB(ship, locator_bot, lost_bot, alpha):
    KB = initial_TypeB_KB(ship)
    move_actions = 0
    detect_actions = 0 

    while True:
        z = typeB_detector(locator_bot, lost_bot, alpha)
        detect_actions += 1
        if z == "found":
            break
        KB = update_typeB_KB(KB, locator_bot, z, alpha)
        target = improved_typeB_target(KB, locator_bot)
        next_cell = move_toward_target(ship, locator_bot, target)
        if next_cell != locator_bot:
            locator_bot = next_cell
            move_actions += 1
    
    total_cost = move_actions + 0.5 * detect_actions
    return total_cost, move_actions, detect_actions

'''
Function run_expected_cost_typeB simulates the expected-cost Type B strategy.
1. Initialize a uniform probability distribution over all open cells.
2. Run the detector and update the KB using Bayes' rule.
3. Select a target using expected_cost_typeB_target.
4. The target selection considers the movement cost to a candidate and an estimate of the remaining search cost if it is incorrect.
5. Move one step toward the selected target using BFS.
6. Repeat until the LostBot is found.
If the selected target is the current LocatorBot position, the function falls back to the baseline target selection strategy.
    Total Cost = Movement Actions + 0.5 * Detector Actions
The function returns the total cost, movement actions, and detector actions.
'''
def run_expected_cost_typeB(ship, locator_bot, lost_bot, alpha):
    KB = initial_TypeB_KB(ship)
    move_actions = 0
    detect_actions = 0 

    while True:
        z = typeB_detector(locator_bot, lost_bot, alpha)
        detect_actions += 1
        if z == "found":
            break
        # Update the probability distribution using the observation
        KB = update_typeB_KB(KB, locator_bot, z, alpha)
        # Choose target using estimated expected cost. 
        target = expected_cost_typeB_target(KB, locator_bot, ship, top_k=8)
        if target == locator_bot:
            target = typeB_target(KB, locator_bot)
        # Move one step along shortest path 
        next_cell = move_toward_target(ship, locator_bot, target)
        if next_cell != locator_bot:
            locator_bot = next_cell
            move_actions += 1
    
    total_cost = move_actions + 0.5 * detect_actions
    return total_cost, move_actions, detect_actions
       
'''
Function free_move_typeB_target selects a detector location when movement is free.
1. Consider every OPEN cell as a possible detector location.
2. For each candidate location, calculate probability of receiving "ping" or "no ping" observation.
3. Estimate remaining search cost after a ping.
4. Estimate remaining search cost after a no-ping observation.
5. Combine estimates into an expected-cost score.
6. Select the detector location with the smallest expected score.
Since movement is free, the strategy focuses on choosing the location that is expected to provide the most useful detector information.
'''
def free_move_typeB_target(KB, ship, alpha):
    validate_alpha(alpha)
    candidates = all_open_cells(ship)
    best_target = None
    best_score = float("inf")

    for candidate in candidates:
        # If LostBot is at this candidate, the detector finds it. Otherwise, calculate the probability of ping or no-ping.
        ping_prob = 0.0
        no_ping_prob = 0.0
        ping_likelihoods = {}
        no_ping_likelihoods = {}

        for cell, prob in KB.items():
            if cell == candidate:
                continue
            dist = euclidean_distance(candidate, cell)
            likelihood_ping = math.exp(-alpha * (dist - 1))
            likelihood_no_ping = 1 - likelihood_ping
            ping_likelihoods[cell] = prob * likelihood_ping
            no_ping_likelihoods[cell] = prob * likelihood_no_ping
            ping_prob += prob * likelihood_ping
            no_ping_prob += prob * likelihood_no_ping

        # Estimate remaining cost after ping 
        expected_after_ping = 0.0
        if ping_prob > 0:
            updated_ping = {cell: value / ping_prob
                            for cell, value in ping_likelihoods.items()}
            max_ping_prob = max(updated_ping.values())
            expected_after_ping = 1 / max_ping_prob
        
        # Estimate remaining cost after no ping 
        expected_after_no_ping = 0.0
        if no_ping_prob > 0:
            updated_no_ping = {cell: value / no_ping_prob
                            for cell, value in no_ping_likelihoods.items()}
            max_no_ping_prob = max(updated_no_ping.values())
            expected_after_no_ping = 1 / max_no_ping_prob

        expected_score = (1 + ping_prob * expected_after_ping + no_ping_prob * expected_after_no_ping)
        if expected_score < best_score:
            best_score = expected_score
            best_target = candidate
        
    return best_target
    
'''
Function run_typeB_free simulates Type B when movement is free.
1. Initialize a uniform probability distribution over all OPEN cells.
2. Use free_move_typeB_target to select the next detector location.
3. Move the LocatorBot directly to that location without movement cost.
4. Run the Type B detector.
5. If the detector returns "found", end the simulation.
6. Otherwise, update the KB using Bayes' rule.
7. Repeat until the LostBot is found.
Since movement is free, only detector actions contribute to the total cost.
    Total Cost = 0.5 * Detector Actions
The function returns the total cost, movement actions, and detector actions.
'''
def run_typeB_free(ship, locator_bot, lost_bot, alpha):
    KB = initial_TypeB_KB(ship)
    detections = 0
    moves = 0

    while True:
        target = free_move_typeB_target(KB, ship, alpha)
        locator_bot = target
        z = typeB_detector(locator_bot, lost_bot, alpha)
        detections += 1
        if z == "found":
            break
        KB = update_typeB_KB(KB, locator_bot, z, alpha)
    cost = 0.5 * detections
    return cost, moves, detections

'''
Function test_typeB_baseline evaluates the baseline Type B strategy over multiple random trials.
'''
def test_typeB_baseline(num_trials, D, alpha):
    costs = []
    total_moves = 0
    total_detections = 0

    for trial in range(num_trials):
        ship = generate_ship(D)
        open_cells = all_open_cells(ship)

        locator_bot, lost_bot = random.sample(open_cells, 2)

        cost, moves, detections = run_typeB_baseline(
            ship, locator_bot, lost_bot, alpha
        )

        costs.append(cost)
        total_moves += moves
        total_detections += detections

    average_cost = sum(costs) / num_trials

    print("Number of trials:", num_trials)
    print("Ship size:", D)
    print("Alpha:", alpha)
    print("Average discovery cost:", average_cost)
    print("Average movement actions:", total_moves / num_trials)
    print("Average detector actions:", total_detections / num_trials)
    print("Minimum cost:", min(costs))
    print("Maximum cost:", max(costs))

'''
Function compare_typeB_free_movement compares Type B baseline strategy, and the two improved strategy with free movement strategy.
'''
def compare_typeB_free_movement(num_trials, D, alpha):
    baseline_costs = []
    improved_costs = []
    expected_costs = []
    free_movement_costs = []

    for _ in range(num_trials):
        ship = generate_ship(D)
        open_cells = all_open_cells(ship)
        locator_bot, lost_bot = random.sample(open_cells, 2)

        # Baseline Type B
        _, _, detections = run_typeB_baseline(ship, locator_bot, lost_bot, alpha)
        baseline_costs.append(0.5 * detections)

        # improved Type B
        _, _, detections = run_improved_typeB(ship, locator_bot, lost_bot, alpha)
        improved_costs.append(0.5 * detections)

        # expected-cost Type B
        _, _, detections = run_expected_cost_typeB(ship, locator_bot, lost_bot, alpha)
        expected_costs.append(0.5 * detections)

        # New free-movement Type B
        _, _, detections = run_typeB_free(ship, locator_bot, lost_bot, alpha)
        free_movement_costs.append(0.5 * detections)

    print(f"\nD={D}, alpha={alpha}, trials={num_trials}")
    print(f"Baseline detector-only cost: {sum(baseline_costs) / num_trials:.2f}")
    print(f"Previous improved detector-only cost: {sum(improved_costs) / num_trials:.2f}")
    print(f"Previous expected-cost detector-only cost: {sum(expected_costs) / num_trials:.2f}")
    print(f"Free-movement detector-only cost: {sum(free_movement_costs) / num_trials:.2f}")


if __name__ == "__main__":
    D = int(input("Enter ship size: "))
    k = int(input("Enter Type A detector radius (k): "))
    ship, locator_bot, lost_bot, KB = initialize_bots(D)

    print("\nGenerated Ship:")
    display_ship(ship)

    print("\nLocatorBot position:", locator_bot)
    print("Knowledge Base (Possible LostBot Locations):", len(KB))

    # BASELINE
    baseline = run_typeA( ship, locator_bot, lost_bot, k, strategy="baseline", seed=440 )

    print("\nTYPE A BASELINE ")
    print("Moves:", baseline["moves"])
    print("Detector actions:", baseline["detections"])
    print("Total cost:", baseline["cost"])

    # IMPROVED
    improved = run_typeA( ship, locator_bot, lost_bot, k, strategy="improved", seed=440)

    print("\nTYPE A IMPROVED")
    print("Moves:", improved["moves"])
    print("Detector actions:", improved["detections"])
    print("Total cost:", improved["cost"])

    improved_v2 = run_typeA( ship, locator_bot, lost_bot, k, strategy="improved_v2", seed=440)

    print("\nTYPE A IMPROVED V2")
    print("Moves:", improved_v2["moves"])
    print("Detector actions:", improved_v2["detections"])
    print("Total cost:", improved_v2["cost"])

    print("\nTYPE A COMPARISON")
    print("Baseline cost:", baseline["cost"])
    print("Improved V1 cost:", improved["cost"])
    print("Improved V2 cost:", improved_v2["cost"])

    results = {
        "Baseline": baseline["cost"],
        "Improved V1": improved["cost"],
        "Improved V2": improved_v2["cost"]
    }

    best_strategy = min(results, key=results.get)

    print("\nBest Type A strategy:", best_strategy)
    print("Lowest cost:", results[best_strategy])
    
    # TYPE B
    print("\nTYPE B TESTING")
    D = int(input("Enter ship size for Type B: ")) 
    alpha = float(input("Enter Type B alpha value: "))

    ship, locator_bot, lost_bot, KB = initialize_bots(D)

    print("\nGenerated Ship:")
    display_ship(ship)

    print("\nLocatorBot position:", locator_bot)
    print("Knowledge Base (Possible LostBot Locations):", len(KB))

    # TYPE B BASELINE
    baseline_cost, baseline_move, baseline_detections = run_typeB_baseline(ship, locator_bot, lost_bot, alpha)

    print("\nTYPE B BASELINE ")
    print("Moves:", baseline_move)
    print("Detector actions:", baseline_detections)
    print("Total cost:", baseline_cost)

    # TYPE B IMPROVED: PROBABILITY-DISTANCE STRATEGY
    improved_cost, improved_move, improved_detections = run_improved_typeB(ship, locator_bot, lost_bot, alpha)

    print("\nTYPE B IMPROVED - PROBABILITY-DISTANCE STRATEGY")
    print("Moves:", improved_move)
    print("Detector actions:", improved_detections)
    print("Total cost:", improved_cost)

    # TYPE B IMPROVED: EXPECTED-COST STRATEGY
    expected_cost, expected_move, expected_detections = run_expected_cost_typeB(ship, locator_bot, lost_bot, alpha)

    print("\nTYPE B IMPROVED - EXPECTED-COST STRATEGY")
    print("Moves:", expected_move)
    print("Detector actions:", expected_detections)
    print("Total cost:", expected_cost)

    # TYPE B IMPROVED: FREE MOVEMENT
    free_cost, free_move, free_detections = run_typeB_free(ship, locator_bot, lost_bot, alpha)

    print("\nTYPE B FREE MOVEMENT")
    print("Moves:", free_move)
    print("Detector actions:", free_detections)
    print("Total cost:", free_cost)

    # TYPE B STRATEGY COMPARISON
    print("\nTYPE B COMPARISON")
    print("Baseline cost:", baseline_cost)
    print("Probability-Distance cost:", improved_cost)
    print("Expected-cost strategy:", expected_cost)
    print("Free movement cost:", free_cost)
