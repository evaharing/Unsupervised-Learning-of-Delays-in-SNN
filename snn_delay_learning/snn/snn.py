# snn/snn.py

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config

from .neuron import Neuron
from .synapse import Synapse

class SNN:
    """
    Class representing a Spiking Neural Network (SNN) with input and output layers connected by synapses.
    The SNN is designed to learn synaptic weights and delays based on input spike patterns and a target time step (t_star).
    Simple learning rules are applied to adjust the weights, bias and delays of the synapses based on the spiking activity of the neurons.
    """
    def __init__(self, snn_layers, input_spikes, delays):
        """
        Initializes the SNN with the given layer sizes, input spikes and synaptic delays.
        :param snn_layers: dictionary containing the sizes of the input and output layers
        :param input_spikes: input spike patterns for the input layer
        :param delays: randomly initialized synaptic delays
        """
        self.neurons = self._generate_neurons(snn_layers)
        self.weights_over_time = {}
        self.delays_over_time = {}
        self._generate_synapses(delays)

        self.input_spikes = input_spikes

        self.iteration = 0

    def _generate_neurons(self, snn_layers):
        """
        Generates neurons for the input and output layers based on the given layer sizes.
        :param snn_layers: dictionary containing the sizes of the input and output layers
        :return: all neurons in the SNN
        """
        neurons = {}
        for name, size in snn_layers.items():
            neurons[name] = [Neuron(index) for index in range(size)]
        return neurons

    def _generate_synapses(self, delays):
        """
        Generates synapses between the input and output neurons with random weights and specified delays.
        :param delays: synaptic delays
        """
        input_neurons = self.neurons["input"]
        output_neurons = self.neurons["output"]

        for i, output_neuron in enumerate(output_neurons):
            for j, input_neuron in enumerate(input_neurons):
                delay = delays[i][j] if i < len(delays) and j < len(delays[i]) else 0
                self.delays_over_time[(i, j)] = [delay]
                # random weights
                weight = np.random.uniform(0.05, 0.15)
                # fixed weight
                # weight = 0.1
                self.weights_over_time[(i, j)] = [weight]
                synapse = Synapse(input_neuron, output_neuron, weight, delay)

                input_neuron.synapses_to_next_layer.append(synapse)
                output_neuron.synapses_to_prev_layer.append(synapse)

    def _generate_input_spikes(self, t):
        """
        Generates input spikes and psp for the input neurons at the current time step.
        :param t: (int) current time step
        """
        for i, input_neuron in enumerate(self.neurons["input"]):
            if t in self.input_spikes.get(i, []):
                self.spike_times["input"][i].append(t)
                self.post_synaptic_potentials[i] += list(range(t, t + input_neuron.membrane_time))

    def _calc_spike_probabilities(self, t):
        """
        Calculates the spiking probabilities for each output neuron at the current time step.
        :param t: (int) current time step
        """
        for i, output_neuron in enumerate(self.neurons["output"]):
            exp_membrane_potential = np.exp(output_neuron.membrane_potential)
            sum_membrane_potentials = sum([np.exp(neuron.membrane_potential) for neuron in self.neurons["output"]])

            # probability of output neuron i to spike at time t
            p = exp_membrane_potential / sum_membrane_potentials
            self.spike_probabilities[t].append(p)

    def _select_output_neuron_to_spike(self, t):
        """
        Selects the output neuron to spike based on the calculated probabilities at the current time step.
        :param t: (int) current time step
        """
        if self.spiking_output_neuron is not None:
            return

        probabilities = self.spike_probabilities[t]
        if len(probabilities) == 0:
            return

        selected_neuron = np.random.choice(len(probabilities), p=probabilities)

        self.spike_times["output"][selected_neuron].append(t)
        self.spiking_output_neuron = self.neurons["output"][selected_neuron]

    def _learn_weights(self, t):
        """
        Learns the synaptic weights based on the spiking activity of the output neuron and the input neurons.
        :param t: (int) current time step
        """
        eta = config.LEARNING_RATE_WEIGHTS

        output_spike = 1 if self.spike_times["output"][self.spiking_output_neuron.index][0] == t else 0

        constant = 10
        if output_spike == 1:
            for synapse in self.spiking_output_neuron.synapses_to_prev_layer:
                input_spike = synapse.input_neuron.is_in_PSP(t - synapse.delay, synapse.input_neuron, self.post_synaptic_potentials)

                if input_spike == 1:
                    synapse.weight += eta * (constant * np.exp(-synapse.weight) - 1)
                elif input_spike == 0:
                    synapse.weight -= eta

                # prevent negative weights
                if synapse.weight < 0:
                    synapse.weight = 0

    def _learn_bias(self, t):
        """
        Learns the bias of the output neuron based on its spiking activity.
        :param t: (int) current time step
        """
        eta = config.LEARNING_RATE_BIAS

        output_spike = 1 if self.spike_times["output"][self.spiking_output_neuron.index][0] == t else 0

        constant = 10
        if output_spike == 1:
            self.spiking_output_neuron.bias += eta * (constant * np.exp(-self.spiking_output_neuron.bias) - 1)

    def _learn_delays(self, t):
        """
        Learns the synaptic delays based on the spiking activity of the output neuron.
        :param t: (int) current time step
        """
        eta = config.LEARNING_RATE_DELAYS

        output_spike = 1 if self.spike_times["output"][self.spiking_output_neuron.index][0] == t else 0

        diff = t - self.spiking_output_neuron.membrane_time / 2

        if output_spike == 1:
            for synapse in self.spiking_output_neuron.synapses_to_prev_layer:
                input_neuron = synapse.input_neuron
                input_spike_times = self.spike_times["input"][input_neuron.index]
                if len(input_spike_times) == 0:
                    continue
                # Note: there is only one spike for each neuron therefore use the first one
                elif input_spike_times[0] + synapse.delay < diff:
                    synapse.delay += eta
                elif input_spike_times[0] + synapse.delay > diff:
                    synapse.delay -= eta

                # prevent negative delays
                if synapse.delay < 0:
                    print("delay is negative")
                    synapse.delay = 0

    def _add_noise_to_input_spikes(self, original_spikes):
        """
        Adds random noise to the input spikes based on the noise level defined in the config or left unchanged.
        Spike times are rounded to integers and clipped to the range of 0 - (t_star - membrane_time / 2).
        :param original_spikes: unchanged spike times without noise
        :return: original_spikes or noisy_input_spikes
        """

        noise_level = config.ADD_NOISE

        # keep original spikes if no noise is added
        if noise_level is None:
            return original_spikes

        noise_ranges = {
            1: (-1, 2),
            2: (-2, 3),
            3: (-4, 5)
        }

        if noise_level not in noise_ranges:
            raise ValueError(f"Invalid noise level: {noise_level}. Must be one of {list(noise_ranges.keys())} or None.")

        min = 0
        max = int(config.T_STAR - config.MEMBRANE_TIME / 2)

        noisy_input_spikes = {}

        for neuron_id, spikes in original_spikes.items():
            noisy_spikes = []
            for spike in spikes:
                if noise_level in noise_ranges:
                    noise = np.random.randint(*noise_ranges[noise_level])
                    spike += noise
                # clip to the range of 0 - (t_star - membrane_time / 2) to keep spikes before t_star
                spike = int(np.clip(spike, min, max))
                noisy_spikes.append(spike)
            noisy_input_spikes[neuron_id] = noisy_spikes

        return noisy_input_spikes

    def _reset(self):
        """
        Resets all variables before each iteration.
        """
        self.spike_times = {
            "input": [[] for _ in self.neurons["input"]],
            "output": [[] for _ in self.neurons["output"]]
        }

        self.post_synaptic_potentials = {
            i: [] for i in range(len(self.neurons["input"]))
        }

        self.output_membrane_potentials = {
            i: [] for i in range(len(self.neurons["output"]))
        }

        self.spike_probabilities = {
            t: [] for t in range(config.SIMULATION_TIME)
        }

        self.spiking_output_neuron = None

    def _record_weights_and_delays(self):
        """
        Records the weights and delays of all synapses over time.
        """
        for i, output_neuron in enumerate(self.neurons["output"]):
            for j, synapse in enumerate(output_neuron.synapses_to_prev_layer):
                self.weights_over_time[(i, j)].append(synapse.weight)
                self.delays_over_time[(i, j)].append(synapse.delay)

    # TODO: only use neurons that specialized on a specific pattern
    def calc_average_neuron_entropy(self, final_spike_probs):
        """
        Calculates the average neuron entropy for the given spike probabilities.
        :param spike_probs: (dict) dictionary of spike probabilities for each pattern
        """
        probs = np.array(list(final_spike_probs.values()), dtype=float)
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

            if not np.isclose(np.sum(norm_probs[:, j]), 1.0, atol=1e-5):
                print(f"Error: Column {j} does not sum to 1")
                print(f"Sum of column {j} = {np.sum(norm_probs[:, j])}")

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
        print(f"    Min (Best) = 0 and Max (Worst) = {np.log(num_patterns):.3f}")

    def new_calc_average_neuron_entropy(self, final_spike_probs):
        """
        Calculates the average neuron entropy for the given spike probabilities and ignores non-specialized neurons.
        :param final_spike_probs: (dict) dictionary of spike probabilities for each pattern
        """
        probs = np.array(list(final_spike_probs.values()), dtype=float)
        num_patterns, num_output_neurons = probs.shape  # M patterns, K neurons

        # filter specialized neurons (non-zero spike probabilities for one or more patterns)
        specialized_neuron_indices = [j for j in range(num_output_neurons) if
                                      not np.allclose(probs[:, j], 0, atol=1e-2)]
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
        print(f"\nNew Average Neuron Entropy: {Hnrn:.3f}")
        print(f"    Min (Best) = 0 and Max (Worst) = {np.log(num_patterns):.3f}")
        print(f"    specialized neuron indices: {specialized_neuron_indices}")

    def calc_average_pattern_entropy(self, final_spike_probs):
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
        print(f"Average Pattern Entropy: {Hpat:.3f}")
        print(f"    Min (Best) = 0 and Max (Worst) = {np.log(num_output_neurons):.3f}")

    def _plot_spikes_and_psp(self):
        """
        Plots the spikes, psp and delayed psp of all neurons over time for one iteration and t_star as a reference point.
        """
        plt.figure(figsize=(12, 6))
        neuron_index = 0
        labels = []

        for i, spike_times in enumerate(self.spike_times["input"]):
            # spikes
            for spike_time in spike_times:
                plt.plot(spike_time, neuron_index, marker='x', color='blue', markersize=6, markeredgewidth=2)

            # psp
            for psp_time in self.post_synaptic_potentials.get(i, []):
                plt.hlines(neuron_index, psp_time, psp_time + 1, "green",
                           linestyle="dashed", linewidth=2)

            # delayed psp
            for psp_time in self.post_synaptic_potentials.get(i, []):
                for j, synapse in enumerate(self.neurons["input"][i].synapses_to_next_layer):
                    delayed_psp_time = psp_time + synapse.delay

                    if synapse.output_neuron.index == self.spiking_output_neuron.index:
                        plt.hlines(neuron_index, delayed_psp_time, delayed_psp_time + 1, "orange",
                                   linestyle="dashed", linewidth=2)

            labels.append(f"Input {i + 1}")
            neuron_index += 1

        # t_star line
        plt.axvline(x=config.T_STAR, color="red", linestyle="-.", linewidth=1, label="t_star")

        plt.xlim(0, config.SIMULATION_TIME)
        plt.xlabel("Time Step in ms")
        plt.ylabel("Input Neurons")
        plt.title(f"Spikes and PSP Over Time in Iteration {self.iteration}")
        # handle y-ticks for large number of neurons
        if len(self.neurons["input"]) <= 10 and len(self.neurons["output"]) <= 3:
            plt.yticks(range(len(labels)), labels)
        else:
            plt.yticks([])
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.grid(axis="y", linestyle="--", alpha=0.7)

        # legend
        plt.plot([], [], marker="x" ,color="blue", linestyle="None", label="Input Spikes")
        plt.plot([], [], color="green", linestyle="dashed", linewidth=2, label="PSP")
        plt.plot([], [], color="orange", linestyle="dashed", linewidth=2, label="Delayed PSP")
        plt.legend(title="Legend", loc="upper right")

        plt.show()

    def _plot_output_membrane_potentials(self):
        """
        Plots the membrane potentials of all output neurons over time for one iteration.
        """
        plt.figure(figsize=(12, 8))

        # highlight the neuron with the highest membrane potential at t_star
        max_potential = float("-inf")
        max_neuron_index = None
        for i, potentials in self.output_membrane_potentials.items():
            value = potentials[config.T_STAR]
            if value > max_potential:
                max_potential = value
                max_neuron_index = i


        for i, potentials in self.output_membrane_potentials.items():
            is_max = i == max_neuron_index
            label = f"z_{i + 1}" if is_max else None
            plt.plot(range(config.SIMULATION_TIME), potentials, label=label, drawstyle="steps-post")

        # t_star line
        plt.axvline(x=config.T_STAR, color="red", linestyle="-.", linewidth=1, label="t_star")

        plt.title(f"Membrane Potentials of Output Neurons Over Time in Iteration {self.iteration}")
        plt.xlabel("Simulation Time in ms")
        plt.ylabel("Membrane Potential u_k(t)")
        plt.legend(title="Output Neuron with highest\nmembrane potential at t_star", loc="upper left")
        plt.grid(True)
        plt.show()

    def plot_weights(self):
        """
        Plots the synaptic weights of all synapses over all training iterations.
        """
        plt.figure(figsize=(12, 8))
        for (i, j), weights in self.weights_over_time.items():
            plt.plot(weights, label=f"weight_{i + 1}{j + 1}", linestyle="-")

        plt.title("Synaptic Weight Changes over Training Iterations")
        plt.xlabel("Training Iterations")
        plt.ylabel("Weight Value")
        # handle many synapses
        if len(self.weights_over_time) < 10:
            plt.legend(title="Weights")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_weights_changes_of_neuron(self, neuron_index):
        """
        Plots the synaptic weights of a specific neuron over all training iterations.
        :param neuron_index: (int) index of the neuron to plot weights for
        """
        # synapses connected to the selected neuron
        relevant_synapses = [(i, j) for (i, j) in self.weights_over_time if i == neuron_index]
        num_synapses = len(relevant_synapses)

        # handle empty synapses
        if num_synapses == 0:
            return

        # subplots
        fig, axes = plt.subplots(num_synapses, 1, figsize=(10, 4 * num_synapses), sharex=True)

        # only one synapse
        if num_synapses == 1:
            axes = [axes]

        for ax, (i, j) in zip(axes, relevant_synapses):
            weights = self.weights_over_time[(i, j)]
            ax.plot(weights, label=f"w_{i + 1}{j + 1}", color="tab:blue")
            ax.set_title(f"Weight Change of w_{i + 1}{j + 1}")
            ax.set_ylabel("Weight Value")
            ax.grid(True)
            ax.legend()

        axes[-1].set_xlabel("Training Iterations")

        fig.suptitle(f"Synaptic Weight Changes of Neuron {neuron_index + 1} over Training Iterations", fontsize=14)
        plt.tight_layout()
        plt.show()

    def plot_delays(self):
        """
        Plots the synaptic delays of all synapses over all training iterations.
        """
        plt.figure(figsize=(12, 8))
        for (i, j), weights in self.delays_over_time.items():
            plt.plot(weights, label=f"delay_{i + 1}{j + 1}", linestyle="-")

        plt.title("Synaptic Delay Changes over Training Iterations")
        plt.xlabel("Training Iterations")
        plt.ylabel("Delay Value")

        # handle many synapses
        if len(self.delays_over_time) < 10:
            plt.legend(title="Delays")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_spike_matrix(self, final_spike_probs):
        """
        Plots the spike probabilities of output neurons for each input pattern in a heatmap matrix.
        :param final_spike_probs: (dict) dictionary of final spike probabilities for each pattern
        """
        patterns = list(final_spike_probs.keys())
        num_output_neurons = len(self.neurons["output"])

        # handle empty patterns
        matrix = np.array([
            final_spike_probs.get(i, [0.0] * num_output_neurons)
            for i in patterns
        ])

        # dynamic figure sizing
        cell_width = 0.4
        cell_height = 0.4
        fig_width = max(8, int(cell_width * num_output_neurons))
        fig_height = max(6, int(cell_height * len(patterns)))

        # dynamic font size
        base_font = 10
        max_dim = max(num_output_neurons, len(patterns))
        font_size = max(6, min(base_font, 120 // max_dim))

        plt.figure(figsize=(fig_width, fig_height))

        ax = sns.heatmap(
            matrix,
            annot=True,
            fmt=".3f",
            cmap="Blues",
            cbar=True,
            xticklabels=[str(i + 1) for i in range(matrix.shape[1])],
            yticklabels=[str(i + 1) for i in patterns],
            linewidths=0.3,
            linecolor="gray",
            annot_kws={"fontsize": font_size}
        )

        cbar = ax.collections[0].colorbar
        cbar.set_label("Spike Probability", rotation=90, labelpad=15)

        ax.invert_yaxis()
        plt.title("Spike Probabilities of Output Neurons per Pattern")
        plt.xlabel("Output Neuron")
        plt.ylabel("Pattern")
        plt.tight_layout()
        plt.show()

    def _print_results_at_time(self, t):
        """
        Prints the membrane potentials of all output neurons, the selected neuron to fire and the spiking probabilities at time step t.
        :param t: (int) time step to print results for
        """
        print(f"Results at time Step: {t}\n" + "=" * 30)

        for i, potential in self.output_membrane_potentials.items():
            print(f"Output Neuron {i + 1}: Membrane Potential = {potential[t]:.4f}")

        if self.spiking_output_neuron is not None:
            print(f"Neuron {self.spiking_output_neuron.index + 1} selected to fire.")
        else:
            print("No neuron selected to fire at this time.")

        probabilities = self.spike_probabilities[t]
        if probabilities is not None:
            for i, prob in enumerate(probabilities):
                print(f"Output Neuron {i + 1}: Spiking Probability = {prob:.4f}")

        print("=" * 40 + "\n")

    def _print_results(self):
        """
        Prints the final parameters of all output neurons, including bias, synaptic weights and delays.
        """
        print("Final Results:\n" + "=" * 30)
        print("Final Bias Values:")
        print("-" * 20)
        for i, output_neuron in enumerate(self.neurons["output"]):
            print(f"  w_{i + 1}0: {round(output_neuron.bias, 4)}")


        print("\nFinal Synaptic Weights w_ki:")
        print("-" * 20)
        for i, output_neuron in enumerate(self.neurons["output"]):
            print(f"Output Neuron {i + 1}:")
            for synapse in output_neuron.synapses_to_prev_layer:
                print(f"  w_{i + 1}{synapse.input_neuron.index + 1}: {round(synapse.weight, 4)}")

        print("\nFinal Synaptic Delays d_ki:")
        print("-" * 20)
        for i, output_neuron in enumerate(self.neurons["output"]):
            print(f"Output Neuron {i + 1}:")
            for synapse in output_neuron.synapses_to_prev_layer:
                print(f"  d_{i + 1}{synapse.input_neuron.index + 1}:  {round(synapse.delay, 4)}")


        print("=" * 40)

    def _print_spikes_and_psp(self):
        """
        Prints the input spike times, post-synaptic potentials of input neurons and output spike times.
        """
        print("input spike times")
        for i in range(len(self.spike_times["input"])):
            print(f"\tneuron {i + 1}: {self.spike_times['input'][i]}")

        print("post synaptic potentials of input neurons")
        for i in range(len(self.post_synaptic_potentials)):
            print(f"\tneuron {i + 1}: {self.post_synaptic_potentials[i]}")

        print("output spike times")
        for i in range(len(self.spike_times["output"])):
            print(f"\tneuron {i + 1}: {self.spike_times['output'][i]}")


    def run(self, input_spike_pattern=None):
        """
        Runs the SNN simulation for a given number of time steps (one iteration).
        :param input_spike_pattern: (dict) input spike pattern for the current iteration
        """

        # use provided input spike pattern or the default one
        original_spikes = input_spike_pattern if input_spike_pattern is not None else self.input_spikes

        # apply random noise to input spikes if specified in the config else use original spikes
        self.input_spikes = self._add_noise_to_input_spikes(original_spikes)

        # reset all variables before each iteration
        self._reset()

        # run simulation
        for t in range(config.SIMULATION_TIME):
            self._generate_input_spikes(t)

            # calculate membrane potential for all output neurons
            for i, neuron in enumerate(self.neurons["output"]):
                neuron.calc_membrane_potential(t, self.post_synaptic_potentials)
                self.output_membrane_potentials[i].append(neuron.membrane_potential)

            # learning happens only at t_star
            if t == config.T_STAR:
                self._calc_spike_probabilities(t)
                self._select_output_neuron_to_spike(t)

                if self.spiking_output_neuron is not None:
                    self._learn_weights(t)
                    # Note: bias learning can have negative impact therefore it is optional
                    if config.LEARN_BIAS:
                        self._learn_bias(t)
                    self._learn_delays(t)

                # optional: uncomment to print results at t_star of each iteration
                # self._print_results_at_time(t)

        self._record_weights_and_delays()

        # plot spikes and psp every Nth iteration and at the last iteration
        if self.iteration % config.PLOT_EVERY_N_ITERATIONS == 0 or self.iteration == config.TRAINING_ITERATIONS - 1:
            self._plot_spikes_and_psp()
            self._plot_output_membrane_potentials()
            # optional: uncomment to print spikes and psp
            # self._print_spikes_and_psp()

