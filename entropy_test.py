import numpy as np

def calc_average_neuron_entropy(spike_probs):
    probs = np.array(list(spike_probs.values()), dtype=float)
    num_patterns, num_output_neurons = probs.shape  # M patterns, K neurons

    norm_probs = np.zeros((num_patterns, num_output_neurons))
    p_log_p = np.zeros((num_patterns, num_output_neurons))

    # normalize over neurons (columns)
    for j in range(num_output_neurons):
        col_sum = np.sum(probs[:, j])
        if col_sum == 0:
            norm_probs[:, j] = 1 / num_patterns
        else:
            norm_probs[:, j] = probs[:, j] / col_sum

        if np.sum(norm_probs[:, j]) != 1:
            print(f"Error: Column {j} does not sum to 1")

    # entropy for each neuron
    entropy_sum = 0
    for j in range(num_output_neurons):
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
    Hnrn = abs(- entropy_sum / num_output_neurons)
    print(f"Average Neuron Entropy: {Hnrn:.3f}")
    print(f"Min (Best) = 0 and Max (Worst) = {np.log(num_patterns):.3f}")


def calc_average_pattern_entropy(spike_probs):
    probs = np.array(list(spike_probs.values()), dtype=float)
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
    print(f"Average Pattern Entropy: {Hpat:.3f}")
    print(f"Min (Best) = 0 and Max (Worst) = {np.log(num_output_neurons):.3f}")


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

    # min neuron entropy, min pattern entropy
    spike_probs = {
        'pattern1': [1, 0, 0, 0],
        'pattern2': [0, 1, 0, 0],
        'pattern3': [0, 0, 1, 0],
        'pattern4': [0, 0, 0, 1]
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

    calc_average_neuron_entropy(spike_probs)
    calc_average_pattern_entropy(spike_probs)