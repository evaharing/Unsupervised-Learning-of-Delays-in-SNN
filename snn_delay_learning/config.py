# config.py

import random
import numpy as np

# Simulation parameters
NUM_PATTERNS = 10
NUM_INPUT_NEURONS = 50
NUM_OUTPUT_NEURONS = 30
SIMULATION_TIME = 80
T_STAR = 60
TRAINING_ITERATIONS = 500          # 50000 (should be enough for 10 patterns, 50 input neurons, 40 output neurons)

# Input patterns
INCLUDE_SILENT_PATTERNS = True      # include neurons that do not spike
PATTERN_RANGE = (0, 55)             # time range for random input spikes
ADD_JITTER = False                  # add jitter of -4 to 4 ms to input spikes

# Neuron parameters
MEMBRANE_TIME = 10                  # membrane time constant (in ms)

# Synapse parameters
DELAY_RANGE = (0, 20)

# Reproducibility
SEED = 42
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)

# Print options
PRINT_INPUT_PATTERNS = True
PRINT_FINAL_SPIKE_PROBS = False

