# main.py

import numpy as np

import config
from snn import SNN
from snn.input_patterns import generate_input_patterns

def main():
    config.set_seed()

    num_patterns = config.NUM_PATTERNS
    num_input_neurons = config.NUM_INPUT_NEURONS
    num_output_neurons = config.NUM_OUTPUT_NEURONS
    include_silent_patterns = config.INCLUDE_SILENT_PATTERNS

    layers = {"input": num_input_neurons, "output": num_output_neurons}

    # generate random input spike patterns
    patterns = generate_input_patterns(num_patterns, num_input_neurons, include_silent_patterns)

    # initialize synaptic delays randomly
    delays = np.random.randint(config.DELAY_RANGE[0], config.DELAY_RANGE[1], (num_input_neurons, num_output_neurons)).tolist()

    # initialize SNN
    snn = SNN(layers, patterns[0], delays)

    spike_probs_per_pattern = {i: [] for i in range(num_patterns)}

    for iteration in range(config.TRAINING_ITERATIONS):
        # select a random an input pattern
        pattern_index = 0 if len(patterns) == 1 else np.random.randint(0, num_patterns)
        input_spike_pattern = patterns[pattern_index]

        snn.iteration = iteration
        snn.run(
            config.SIMULATION_TIME,
            config.T_STAR,
            input_spike_pattern,
            config.ADD_JITTER
        )

        # save final spike probabilities for each pattern at t_star
        spike_probs_per_pattern[pattern_index].append(snn.spike_probabilities[config.T_STAR])

    # compute final, rounded spike probabilities
    final_spike_probs = {
        i: [round(p, 3) for p in probs[-1]] if probs else []
        for i, probs in spike_probs_per_pattern.items()
    }

    if config.PRINT_FINAL_SPIKE_PROBS:
        print(f"\n=== Final Spike Probabilities ===")
        for i, probs in final_spike_probs.items():
            print(f"Pattern {i + 1}: {probs}")

    # entropy of neurons and patterns
    print(f"\n=== Entropy ===")
    snn.calc_average_neuron_entropy(final_spike_probs)
    snn.calc_average_pattern_entropy(final_spike_probs)

    # visualizations
    snn.plot_spike_matrix(final_spike_probs)

    snn.plot_weights()
    # uncomment to plot weights changes of individual neurons
    # for i in range(num_output_neurons):
    #    snn.plot_weights_changes_of_neuron(i)

    snn.plot_delays()

if __name__ == "__main__":
    main()
