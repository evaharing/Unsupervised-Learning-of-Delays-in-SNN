import numpy as np

def calc_average_neuron_entropy(spike_probs):
    probs = np.array(list(spike_probs.values()))
    num_patterns = probs.shape[0]  # M
    num_output_neurons = probs.shape[1]  # K

    # normalize
    norm_probs = np.zeros((num_patterns, num_output_neurons))
    p_log_p = np.zeros((num_patterns, num_output_neurons))

    entropy_sum = 0
    for i in range(num_patterns):
        p_log_p_sum = 0
        for j in range(num_output_neurons):
            # prevent division by zero if all p_ij are zero
            if np.sum(probs[i]) == 0:
                norm_probs[i][j] = 1 / num_patterns
            else:
                norm_probs[i][j] = probs[i][j] / np.sum(probs[i])

            if probs[i][j] == 0: # TODO: probs oder norm_probs?
                p_log_p[i][j] = 0
            else:
                p_log_p[i][j] = norm_probs[i][j] * np.log(norm_probs[i][j])

            p_log_p_sum += p_log_p[i][j]
        entropy_sum += p_log_p_sum

    # average neuron entropy
    Hnrn = - entropy_sum / num_output_neurons
    print(f"Average Neuron Entropy: {Hnrn:.3f}")
    print(f"Min (Best) = 0 and Max (Worst) = {np.log(num_patterns):.3f}")


def calc_average_pattern_entropy(spike_probs):
    probs = np.array(list(spike_probs.values()))
    num_patterns = probs.shape[0]  # M
    num_output_neurons = probs.shape[1]  # K

    # normalize
    norm_probs = np.zeros((num_patterns, num_output_neurons))
    p_log_p = np.zeros((num_patterns, num_output_neurons))

    entropy_sum = 0
    for i in range(num_patterns):
        p_log_p_sum = 0
        for j in range(num_output_neurons):
            # prevent division by zero if all p_ij are zero
            if np.sum(probs[i]) == 0:
                norm_probs[i][j] = 1 / num_patterns
            else:
                norm_probs[i][j] = probs[i][j] / np.sum(probs[i])

            if probs[i][j] == 0: # TODO: probs oder norm_probs?
                p_log_p[i][j] = 0
            else:
                p_log_p[i][j] = norm_probs[i][j] * np.log(norm_probs[i][j])

            p_log_p_sum += p_log_p[i][j]
        entropy_sum += p_log_p_sum

    # average pattern entropy
    Hpat = - entropy_sum / num_patterns
    print(f"Average Pattern Entropy: {Hpat:.3f}")
    print(f"Min (Best) = 0 and Max (Worst) = {np.log(num_output_neurons):.3f}")


if __name__ == "__main__":
    # different spike probability patterns
    spike_probs = {
        'pattern1': [1, 1, 1, 1],
        'pattern2': [1, 1, 1, 1],
        'pattern3': [1, 1, 1, 1]
    }

    spike_probs = {
        'pattern1': [0, 0, 0, 0],
        'pattern2': [0, 1, 0.5, 0.3],
        'pattern3': [0, 0, 0.5, 0.5]
    }

    spike_probs = {
        'pattern1': [1, 0, 0, 0],
        'pattern2': [1, 0, 0, 0],
        'pattern3': [1, 0, 0, 0]
    }

    spike_probs = {
        'pattern1': [1, 0, 0, 0],
        'pattern2': [0, 1, 0, 0],
        'pattern3': [0, 0, 1, 0]
    }

    calc_average_neuron_entropy(spike_probs)
    calc_average_pattern_entropy(spike_probs)