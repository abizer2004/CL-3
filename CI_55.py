import random
import math

# Coconut milk spray drying data [inlet_temp, feed_rate] -> moisture
DATA = [
    ([150, 20], 3.2), ([160, 25], 2.8), ([170, 30], 2.4),
    ([180, 20], 2.1), ([190, 25], 1.9), ([200, 30], 1.7),
]

# Neural Network predict
def nn_predict(inputs, weights):
    h1 = math.tanh(inputs[0]/200 * weights[0] + inputs[1]/30 * weights[1])
    h2 = math.tanh(inputs[0]/200 * weights[2] + inputs[1]/30 * weights[3])
    out = h1 * weights[4] + h2 * weights[5]
    return out

# Fitness = how well NN predicts (lower MSE = better)
def fitness(weights):
    mse = sum((nn_predict(x, weights) - y) ** 2 for x, y in DATA) / len(DATA)
    return -mse  # negative because GA maximizes

# GA operators
def init_population(pop_size, length):
    return [[random.uniform(-1, 1) for _ in range(length)] for _ in range(pop_size)]

def crossover(p1, p2):
    pt = random.randint(1, len(p1) - 1)
    return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]

def mutate(chrom, rate=0.1):
    return [g + random.uniform(-0.5, 0.5) if random.random() < rate else g for g in chrom]

# Main GA loop
POP_SIZE, GENERATIONS, W_LENGTH = 10, 20, 6

population = init_population(POP_SIZE, W_LENGTH)
print("=== Hybrid GA-Neural Network: Coconut Milk Spray Drying ===\n")

for gen in range(1, GENERATIONS + 1):
    population = sorted(population, key=fitness, reverse=True)
    p1, p2     = population[0], population[1]
    c1, c2     = crossover(p1, p2)
    c1, c2     = mutate(c1), mutate(c2)
    population[-1], population[-2] = c1, c2
    best_mse   = -fitness(population[0])
    print(f"Gen {gen:02d} | MSE: {best_mse:.4f}")

# Result
best_weights = max(population, key=fitness)
print("\n=== Final Result ===")
print(f"Best Weights : {[round(w, 3) for w in best_weights]}")
print(f"Best MSE     : {-fitness(best_weights):.4f}")
print("\nPredictions vs Actual:")
for x, y in DATA:
    pred = nn_predict(x, best_weights)
    print(f"  Input {x} | Predicted: {pred:.2f} | Actual: {y}")