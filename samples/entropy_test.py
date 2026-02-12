import numpy as np

"""
This file is for testing the entropy calculations used in the project
"""

# only consider specialized neurons
def calc_average_neuron_entropy(final_spike_probs):
    """
    Calculates the average neuron entropy for the given spike probabilities and ignores non-specialized neurons.
    :param final_spike_probs: (dict) dictionary of spike probabilities for each pattern
    """
    probs = np.array(list(final_spike_probs.values()), dtype=float)
    num_patterns, num_output_neurons = probs.shape  # M patterns, K neurons

    # filter specialized neurons (non-zero spike probabilities for one or more patterns)
    specialized_neuron_indices = [j for j in range(num_output_neurons) if not np.allclose(probs[:, j], 0, atol=1e-2)]
    if not specialized_neuron_indices:
        print("No specialized neurons found. Average Neuron Entropy = 0.000")
        return 0.0

    norm_probs = np.zeros((num_patterns, num_output_neurons))
    p_log_p = np.zeros((num_patterns, num_output_neurons))

    # normalize over neurons (columns)
    for j in specialized_neuron_indices:
        col_sum = np.sum(probs[:, j])
        if col_sum == 0:
            norm_probs[:, j] = 1 / num_patterns
        else:
            norm_probs[:, j] = probs[:, j] / col_sum

        if not np.isclose(np.sum(norm_probs[:, j]), 1.0, atol=1e-5):
            print(f"Error: Column {j} does not sum to 1")
            print(f"Sum of column {j} = {np.sum(norm_probs[:, j])}")

    # entropy for each neuron
    entropy_sum = 0
    for j in specialized_neuron_indices:
        p_log_p_sum = 0
        for i in range(num_patterns):
            p_norm = norm_probs[i][j]
            if p_norm != 0:
                p_log_p[i][j] = p_norm * np.log(p_norm)
            else:
                p_log_p[i][j] = 0
            p_log_p_sum += p_log_p[i][j]

        entropy_sum += p_log_p_sum

    # average neuron entropy
    Hnrn = abs(- entropy_sum / len(specialized_neuron_indices))
    print(f"\nAverage Neuron Entropy: {Hnrn:.3f}")
    print(f"    Min (Best) = 0 and Max (Worst) = {np.log(num_patterns):.3f}")
    print(f"    specialized neuron indices: {specialized_neuron_indices}")


def calc_average_pattern_entropy(final_spike_probs):
    """
    Calculates the average pattern entropy for the given spike probabilities.
    :param spike_probs: (dict) dictionary of spike probabilities for each pattern
    """
    probs = np.array(list(final_spike_probs.values()), dtype=float)
    num_patterns, num_output_neurons = probs.shape  # M patterns, K neurons

    p_log_p = np.zeros((num_patterns, num_output_neurons))

    entropy_sum = 0
    for i in range(num_patterns):
        p_log_p_sum = 0
        for j in range(num_output_neurons):
            p = probs[i][j]
            if p != 0:
                p_log_p[i][j] = p * np.log(p)
            else:
                p_log_p[i][j] = 0
            p_log_p_sum += p_log_p[i][j]

        entropy_sum += p_log_p_sum

    # average pattern entropy
    Hpat = abs(- entropy_sum / num_patterns)
    print(f"\nAverage Pattern Entropy: {Hpat:.3f}")
    print(f"    Min (Best) = 0 and Max (Worst) = {np.log(num_output_neurons):.3f}")


if __name__ == "__main__":
    # different spike probability patterns

    # balanced medium entropy
    spike_probs = {
        'pattern1': [0.5, 0.5, 0, 0],
        'pattern2': [0, 0.5, 0.5, 0],
        'pattern3': [0, 0, 0.5, 0.5]
    }

    # max neuron entropy, min pattern entropy
    spike_probs = {
        'pattern1': [0, 0, 0, 0],
        'pattern2': [0, 0, 0, 0],
        'pattern3': [0, 0, 0, 0]
    }

    # max neuron entropy, min pattern entropy
    spike_probs = {
        'pattern1': [1, 0, 0, 0],
        'pattern2': [1, 0, 0, 0],
        'pattern3': [1, 0, 0, 0]
    }

    spike_probs = {
        'pattern1': [0.25, 0.25, 0.25, 0.25],
        'pattern2': [0.25, 0.25, 0.25, 0.25],
        'pattern3': [0.25, 0.25, 0.25, 0.25],
        'pattern4': [0.25, 0.25, 0.25, 0.25]
    }

    # max neuron entropy, min pattern entropy
    spike_probs = {
        'pattern1': [1, 1, 1, 1],
        'pattern2': [1, 1, 1, 1],
        'pattern3': [1, 1, 1, 1]
    }

    # random pattern
    spike_probs = {
        'pattern1': [0.8, 0.1, 0.1, 0.0],
        'pattern2': [0.0, 1.0, 0.0, 0.0],
        'pattern3': [0.2, 0.0, 0.7, 0.1]
    }

    # 2 neurons specialized on pattern 1 and some none specialized neurons
    spike_probs = {
        'pattern1': [1, 0, 0, 0, 0],
        'pattern2': [1, 0, 0, 0, 0],
        'pattern3': [0, 0, 1, 0, 0],
        'pattern4': [0, 0, 0, 1, 0]
    }

    # optimal entropy and some none specialized neurons
    spike_probs = {
        'pattern1': [0, 1, 0, 0, 0, 0, 0, 0],
        'pattern2': [0, 0, 1, 0, 0, 0, 0, 0],
        'pattern3': [0, 0, 0, 0, 1, 0, 0, 0],
        'pattern4': [0, 0, 0, 0, 0, 0, 0, 0]
    }

    # min neuron entropy, min pattern entropy
    spike_probs = {
        'pattern1': [1, 0, 0, 0],
        'pattern2': [0, 1, 0, 0],
        'pattern3': [0, 0, 1, 0],
        'pattern4': [0, 0, 0, 1]
    }

    # 2 neurons specialized on pattern 1
    spike_probs = {
        'pattern1': [1, 0, 0, 0, 0, 0, 0, 0],
        'pattern2': [1, 0, 0, 0, 0, 0, 0, 0],
        'pattern3': [0, 0, 1, 0, 0, 0, 0, 0],
        'pattern4': [0, 0, 0, 1, 0, 0, 0, 0]
    }

    spike_probs = {
        'pattern1': [1, 0, 0, 0, 0, 0, 0, 0],
        'pattern2': [1, 0, 0, 0, 0, 0, 0, 0],
        'pattern3': [0, 0, 1, 0, 0, 0, 0, 0],
        'pattern4': [0, 0, 0, 1, 0, 0, 0, 0],
    }

    spike_probs = {
        'pattern1': [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        'pattern2': [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        'pattern3': [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        'pattern4': [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        'pattern5': [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        'pattern6': [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        'pattern7': [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        'pattern8': [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        'pattern9': [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        'pattern10': [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    }

    # real data 1 neuron specialized on 2 patterns
    spike_probs = {
        0: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        1: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        2: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        3: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        4: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        5: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        6: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        7: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        8: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        9: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    # real data each neuron is specialized on one pattern or none
    spike_probs = {
        0: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        1: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        2: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        3: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        4: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        5: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        6: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        7: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        8: [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        9: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    calc_average_neuron_entropy(spike_probs)
    calc_average_pattern_entropy(spike_probs)
