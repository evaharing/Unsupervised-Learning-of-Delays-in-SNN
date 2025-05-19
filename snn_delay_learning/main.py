# main.py

import numpy as np
import config

from snn import SNN

def main():
    num_patterns = config.NUM_PATTERNS
    num_input_neurons = config.NUM_INPUT_NEURONS
    num_output_neurons = config.NUM_OUTPUT_NEURONS

    layers = {"input": num_input_neurons, "output": num_output_neurons}

    # spacial distributed input spikes
    include_silent_patterns = config.INCLUDE_SILENT_PATTERNS

    patterns = []
    for _ in range(num_patterns):
        pattern = {}

        if include_silent_patterns:
            neuron_ids = list(range(layers["input"]))
            np.random.shuffle(neuron_ids)

            # half of the neurons are spiking, half are silent
            spiking_neurons = neuron_ids[:layers["input"] // 2]
            silent_neurons = neuron_ids[layers["input"] // 2:]

            for i in range(layers["input"]):
                if i in spiking_neurons:
                    # random input spike
                    pattern[i] = [np.random.randint(config.PATTERN_RANGE[0], config.PATTERN_RANGE[1])]
                else:
                    # no input spike
                    pattern[i] = []
        else:
            # all random input spikes
            for i in range(layers["input"]):
                pattern[i] = [np.random.randint(config.PATTERN_RANGE[0], config.PATTERN_RANGE[1])]

        patterns.append(pattern)


    # 2 fixed input spikes
    # input_spikes = {0: [10], 1: [25], 2: [40]}
    # patterns[0] = input_spikes
    # input_spikes2 = {0: [10], 1: [10], 2: [10]}
    # patterns[1] = input_spikes2

    print("Input Patterns:")
    for _ in range(num_patterns):
        print(patterns[_])

    # random start delays for synapses
    delays = np.random.randint(config.DELAY_RANGE[0], config.DELAY_RANGE[1], (layers["input"], layers["output"])).tolist()

    snn = SNN(layers, patterns[0], delays)

    spike_probs_per_pattern = {i: [] for i in range(num_patterns)}

    for iteration in range(config.TRAINING_ITERATIONS):
        # print(f"\n=== Training Iteration {iteration} ===")

        # select a random pattern
        if len(patterns) == 1:
            pattern_index = 0
        else:
            pattern_index = np.random.randint(0, num_patterns)

        input_spike_pattern = patterns[pattern_index]

        snn.iteration = iteration
        snn.run(config.SIMULATION_TIME, config.T_STAR, input_spike_pattern=input_spike_pattern, jitter=config.ADD_JITTER)

        # save final spike probabilities for each pattern
        spike_probs_per_pattern[pattern_index].append(snn.spike_probabilities[config.T_STAR])

    final_spike_probs = {
        i: [round(p, 3) for p in probs[-1]] if probs else []
        for i, probs in spike_probs_per_pattern.items()
    }

    # print("Final Spike Probabilities:")
    # for i, probs in final_spike_probs.items():
    #     print(f"Pattern {i + 1}: {probs}")

    # average entropy
    snn.calc_average_neuron_entropy(final_spike_probs)
    snn.calc_average_pattern_entropy(final_spike_probs)

    # plots
    snn.plot_spike_matrix(final_spike_probs)

    snn.plot_weights()
    #for i in range(layers["output"]):
    #    snn.plot_weights_changes_of_neuron(i)

    # weights changes of first two neurons
    #snn.plot_weights_changes_of_neuron(0)
    #snn.plot_weights_changes_of_neuron(1)

    snn.plot_delays()

if __name__ == "__main__":
    main()
