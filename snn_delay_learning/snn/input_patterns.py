# input_patterns.py

import numpy as np
import config

def generate_input_patterns(num_patterns, num_input_neurons, include_silent_patterns):
    """
    Generate input patterns for the SNN.
    :param num_patterns: (int) Number of input patterns to generate.
    :param num_input_neurons: (int) Number of input neurons.
    :param include_silent_patterns: (bool) Whether to include silent patterns (neurons that do not spike).
    :return: input patterns: (List[Dict[int, List[int]]]) List of input patterns, where each pattern is a dictionary, mapping neuron indices to lists of spike times.
    """

    patterns = []
    for _ in range(num_patterns):
        pattern = {}

        if include_silent_patterns:
            neuron_ids = list(range(num_input_neurons))
            np.random.shuffle(neuron_ids)

            # half of the neurons spike, the rest are silent
            spiking_neurons = neuron_ids[:num_input_neurons // 2]

            for i in range(num_input_neurons):
                if i in spiking_neurons:
                    # random input spike
                    pattern[i] = [np.random.randint(*config.PATTERN_RANGE)]
                else:
                    # no input spike for silent neurons
                    pattern[i] = []
        else:
            # all random input spikes
            for i in range(num_input_neurons):
                pattern[i] = [np.random.randint(*config.PATTERN_RANGE)]

        patterns.append(pattern)

    if config.PRINT_INPUT_PATTERNS:
        print(f"=== Input Patterns ===")
        for i, pattern in enumerate(patterns):
            print(f"Pattern {i + 1}: {pattern}")

    return patterns

