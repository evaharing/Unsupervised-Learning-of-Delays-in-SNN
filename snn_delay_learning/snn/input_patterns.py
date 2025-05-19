# input_patterns.py

import numpy as np
import config

def generate_input_patterns(num_patterns, num_input_neurons, include_silent_patterns):
    patterns = []
    for _ in range(num_patterns):
        pattern = {}

        if include_silent_patterns:
            neuron_ids = list(range(num_input_neurons))
            np.random.shuffle(neuron_ids)

            # half of the neurons are spiking, half are silent
            spiking_neurons = neuron_ids[:num_input_neurons // 2]
            silent_neurons = neuron_ids[num_input_neurons // 2:]

            for i in range(num_input_neurons):
                if i in spiking_neurons:
                    # random input spike
                    pattern[i] = [np.random.randint(*config.PATTERN_RANGE)]
                else:
                    # no input spike
                    pattern[i] = []
        else:
            # all random input spikes
            for i in range(num_input_neurons):
                pattern[i] = [np.random.randint(*config.PATTERN_RANGE)]

        patterns.append(pattern)

    # Uncomment the following lines to use 2 fixed input spikes for testing
    # input_spikes = {0: [10], 1: [25], 2: [40]}
    # patterns[0] = input_spikes
    # input_spikes2 = {0: [10], 1: [10], 2: [10]}
    # patterns[1] = input_spikes2

    return patterns

