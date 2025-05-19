# snn/snn.py

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config

from .neuron import Neuron
from .synapse import Synapse

class SNN:
    def __init__(self, snn_layers, input_spikes, delays):
        self.neurons = self._generate_neurons(snn_layers)
        self.weights_over_time = {}
        self.delays_over_time = {}
        self._generate_synapses(delays)

        self.input_spikes = input_spikes

        self.iteration = 0

    def _generate_neurons(self, snn_layers):
        neurons = {}
        for name, size in snn_layers.items():
            neurons[name] = [Neuron(index) for index in range(size)]
        return neurons

    def _generate_synapses(self, delays):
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
        for i, input_neuron in enumerate(self.neurons["input"]):
            if t in self.input_spikes.get(i, []):
                self.spike_times["input"][i].append(t)
                self.post_synaptic_potentials[i] += list(range(t, t + input_neuron.membrane_time))

    def _calc_spike_probabilities(self, t):
        for i, output_neuron in enumerate(self.neurons["output"]):
            exp_membrane_potential = np.exp(output_neuron.membrane_potential)
            sum_membrane_potentials = sum([np.exp(neuron.membrane_potential) for neuron in self.neurons["output"]])

            # probability of output neuron i to spike at time t
            p = exp_membrane_potential / sum_membrane_potentials
            self.spike_probabilities[t].append(p)

    def _select_output_neuron_to_spike(self, t):
        if self.spiking_output_neuron is not None:
            return

        probabilities = self.spike_probabilities[t]
        if len(probabilities) == 0:
            return

        selected_neuron = np.random.choice(len(probabilities), p=probabilities)

        self.spike_times["output"][selected_neuron].append(t)
        self.spiking_output_neuron = self.neurons["output"][selected_neuron]

    def _learn_weights(self, t, eta=0.001):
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

    def _learn_bias(self, t, eta=0.1):
        output_spike = 1 if self.spike_times["output"][self.spiking_output_neuron.index][0] == t else 0

        constant = 10
        if output_spike == 1:
            self.spiking_output_neuron.bias += eta * (constant * np.exp(-self.spiking_output_neuron.bias) - 1)

    def _learn_delays(self, t, eta=1):
        output_spike = 1 if self.spike_times["output"][self.spiking_output_neuron.index][0] == t else 0

        diff = t - self.spiking_output_neuron.membrane_time / 2

        if output_spike == 1:
            for synapse in self.spiking_output_neuron.synapses_to_prev_layer:
                input_neuron = synapse.input_neuron
                input_spike_times = self.spike_times["input"][input_neuron.index]
                if len(input_spike_times) == 0:
                    continue
                # todo: do this for all spikes of an input neuron not only the last
                elif input_spike_times[0] + synapse.delay < diff:
                    synapse.delay += eta
                elif input_spike_times[0] + synapse.delay > diff:
                    synapse.delay -= eta

                # prevent negative delays
                if synapse.delay < 0:
                    print("delay is negative")
                    synapse.delay = 0

    def _add_jitter_to_input_spikes(self, original_spikes, jitter, t_star):
        jittered_input_spikes = {}

        for i in range(len(original_spikes)):
            jittered_input_spikes[i] = []
            for j in range(len(original_spikes[i])):
                spike_time = original_spikes[i][j]

                if jitter == 1:
                    jittered = spike_time + np.random.uniform(-1.0, 2.0)
                elif jitter == 2:
                    jittered = spike_time + np.random.uniform(-2.5, 3.5)
                elif jitter == 3:
                    jittered = spike_time + np.random.uniform(-4, 4 + 1)
                else:
                    jittered = spike_time

                # round to integer
                jittered = int(jittered)

                # clip to range of 0 - 55
                jittered = min(max(0, jittered), t_star - 5)
                jittered_input_spikes[i].append(jittered)

        return jittered_input_spikes

    def _reset(self):
        # reset spike times
        self.spike_times = {
            "input": [[] for _ in self.neurons["input"]],
            "output": [[] for _ in self.neurons["output"]]
        }

        # reset post-synaptic potentials
        self.post_synaptic_potentials = {
            i: [] for i in range(len(self.neurons["input"]))
        }

        # reset output membrane potentials
        self.output_membrane_potentials = {
            i: [] for i in range(len(self.neurons["output"]))
        }

        # reset spike probabilities
        self.spike_probabilities = {
            t: [] for t in range(config.SIMULATION_TIME)
        }

        # reset spiking output neuron
        self.spiking_output_neuron = None

    def _record_weights_and_delays(self):
        for i, output_neuron in enumerate(self.neurons["output"]):
            for j, synapse in enumerate(output_neuron.synapses_to_prev_layer):
                self.weights_over_time[(i, j)].append(synapse.weight)
                self.delays_over_time[(i, j)].append(synapse.delay)

    def calc_average_neuron_entropy(self, spike_probs):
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

    def calc_average_pattern_entropy(self, spike_probs):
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
        print(f"    Min (Best) = 0 and Max (Worst) = {np.log(num_output_neurons):.3f}")

    def _plot_spikes(self, time_steps):
        plt.figure(figsize=(12, 6))
        colors = {"input": "blue", "output": "red"}
        neuron_index = 0
        labels = []

        for layer in ["input", "output"]:
            for i, spike_times in enumerate(self.spike_times[layer]):
                if len(spike_times) > 0:
                    for spike_time in spike_times:
                        plt.vlines(spike_time, neuron_index - 0.1, neuron_index + 0.1,
                                   color=colors[layer], linewidth=3)
                else:
                    # empty line for neurons with no spikes
                    plt.vlines(-1, neuron_index - 0.1, neuron_index + 0.1, color="none", linewidth=3)

                labels.append(f"{layer.capitalize()} {i + 1}")
                neuron_index += 1


        plt.xlim(0, time_steps)
        plt.xlabel("Time Step")
        plt.ylabel("Neurons")
        plt.title("Spikes Over Time")
        plt.yticks(range(len(labels)), labels)
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.grid(axis="y", linestyle="--", alpha=0.7)

        plt.plot([], [], color=colors["input"], linewidth=2, label="Input Spikes")
        plt.plot([], [], color=colors["output"], linewidth=2, label="Output Spikes")
        plt.legend(title="Legend", loc="upper right")

        plt.show()

    def _plot_spikes_and_psp(self):
        plt.figure(figsize=(12, 6))
        neuron_index = 0
        labels = []

        for i, spike_times in enumerate(self.spike_times["input"]):
            # spikes
            for spike_time in spike_times:
                plt.vlines(spike_time, neuron_index - 0.1, neuron_index + 0.1,
                           "blue", linewidth=3)

            # psp
            for psp_time in self.post_synaptic_potentials.get(i, []):
                plt.hlines(neuron_index, psp_time, psp_time + 1, "green",
                           linestyle="dashed", linewidth=2)

            # delayed psp
            for psp_time in self.post_synaptic_potentials.get(i, []):
                for j, synapse in enumerate(self.neurons["input"][i].synapses_to_next_layer):
                    delayed_psp_time = psp_time + synapse.delay

                    if synapse.output_neuron.index == self.spiking_output_neuron.index:
                        plt.hlines(neuron_index + 0.1, delayed_psp_time, delayed_psp_time + 1, "orange",
                                   linestyle="dashed", linewidth=2)

            labels.append(f"Input {i + 1}")
            neuron_index += 1

        # output spikes
        for i, spike_times in enumerate(self.spike_times["output"]):
            if len(spike_times) > 0:
                for spike_time in spike_times:
                    plt.vlines(spike_time, neuron_index - 0.1, neuron_index + 0.1,
                               "red", linewidth=3)
            else:
                # empty line for output neurons with no spikes
                plt.vlines(-1, neuron_index - 0.1, neuron_index + 0.1, color="none", linewidth=3)

            labels.append(f"Output {i + 1}")
            neuron_index += 1

        plt.xlim(0, config.SIMULATION_TIME)
        plt.xlabel("Time Step in ms")
        plt.ylabel("Neurons")
        plt.title(f"Spikes and PSP Over Time in Iteration {self.iteration}")
        # handle y-ticks for large number of neurons
        if len(self.neurons["input"]) <= 10 and len(self.neurons["output"]) <= 3:
            plt.yticks(range(len(labels)), labels)
        else:
            plt.yticks([])
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.grid(axis="y", linestyle="--", alpha=0.7)

        # legend
        plt.plot([], [], color="blue", linewidth=2, label="Input Spikes")
        plt.plot([], [], color="red", linewidth=2, label="Output Spikes")
        plt.plot([], [], color="green", linestyle="dashed", linewidth=2, label="PSP")
        plt.plot([], [], color="orange", linestyle="dashed", linewidth=2, label="Delayed PSP")
        plt.legend(title="Legend", loc="upper right")

        plt.show()

    def _plot_output_membrane_potentials(self):
        """
        Plots the membrane potentials of all output neurons over time for one iteration.
        """
        plt.figure(figsize=(12, 8))

        for i, potentials in self.output_membrane_potentials.items():
            plt.plot(range(config.SIMULATION_TIME), potentials, label=f"Output Neuron {i + 1}", drawstyle="steps-post")

        plt.title(f"Membrane Potentials of Output Neurons Over Time in Iteration: {self.iteration}")
        plt.xlabel("Simulation Time in ms")
        plt.ylabel("Membrane Potential u_k(t)")
        # handle many output neurons
        if len(self.neurons["output"]) < 10:
            plt.legend(title="Output Neurons")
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

        plt.yticks(fontsize=font_size)

        cbar = ax.collections[0].colorbar
        cbar.set_label("Spike Probability", rotation=90, labelpad=15, fontsize=font_size)

        ax.invert_yaxis()
        plt.title("Spike Probabilities of Output Neurons per Pattern", fontsize=font_size + 2)
        plt.xlabel("Output Neuron", fontsize=font_size)
        plt.ylabel("Pattern", fontsize=font_size)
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


    def run(self, t_star, input_spike_pattern=None, jitter=None):
        """
        Runs the SNN simulation for a given number of time steps (one iteration).
        :param t_star: (int) target time step for learning
        :param input_spike_pattern: (dict) input spike pattern for the current iteration
        :param jitter: (None or int) random jitter to add to input spikes
        """

        # use provided input spike pattern or the default one
        original_spikes = input_spike_pattern if input_spike_pattern is not None else self.input_spikes

        # apply random jitter to input spikes
        self.input_spikes = (
            self._add_jitter_to_input_spikes(original_spikes, jitter, t_star)
            if jitter is not None else original_spikes
        )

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
            if t == t_star:
                self._calc_spike_probabilities(t)
                self._select_output_neuron_to_spike(t)

                if self.spiking_output_neuron is not None:
                    self._learn_weights(t)
                    # optional: uncomment to learn bias
                    # self._learn_bias(t)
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

