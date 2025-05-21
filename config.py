# config.py

"""
This config allows to change parameters of the simulation and print options
"""

import random
import numpy as np

# Simulation parameters
NUM_PATTERNS = 10                                       # number of input spike patterns > 0
NUM_INPUT_NEURONS = 50                                  # number of input neurons > 0
NUM_OUTPUT_NEURONS = 30                                 # number of output neurons > 0
SIMULATION_TIME = 80                                    # simulation time (in ms) > 0
T_STAR = 60                                             # target time step (in ms) 0 <= t_star < simulation_time
TRAINING_ITERATIONS = 5000                              # amount of training iterations > 0
                                                        # 5000 (should be enough for 10 patterns, 50 input neurons, 30 output neurons)

# Neuron parameters
MEMBRANE_TIME = 10                                      # membrane time constant (in ms)

# Input patterns
INCLUDE_SILENT_PATTERNS = True                          # include neurons that do not spike
PATTERN_RANGE = (0, T_STAR - MEMBRANE_TIME / 2)         # time range for random input spikes
ADD_NOISE = None                                        # options: None (no noise), 1 (noise of 1 ms in both directions), 2 (noise of 2 ms in both directions), 3 (noise of 4 ms in both directions)


# Synapse parameters
DELAY_RANGE = (0, 20)

# Training parameters
LEARNING_RATE_WEIGHTS = 0.001                           # learning rate of synaptic weight updates (optimal: 0.001)
LEARNING_RATE_DELAYS = 1                                # learning rate of synaptic delay updates (optimal: 1)
LEARN_BIAS = False                                      # learn bias (True) or not (False)
LEARNING_RATE_BIAS = 0.1                                # learning rate of bias updates (optimal: 0.1)


# Reproducibility
SEED = 42
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)

# Print and plot options
PRINT_INPUT_PATTERNS = True                             # optionally print all input patterns
PRINT_FINAL_SPIKE_PROBS = True                          # optionally print all final spike probabilities
PLOT_EVERY_N_ITERATIONS = 100                           # plot every n iterations

