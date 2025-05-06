import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


class Synapse:
    def __init__(self, input_neuron, output_neuron, weight, delay):
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron
        self.weight = weight
        self.delay = delay

class Neuron:
    def __init__(self, index):
        self.index = index
        self.synapses_to_next_layer = []
        self.synapses_to_prev_layer = []

        self.membrane_potential = 0
        self.bias = 0.1
        self.membrane_time = 10

    # membrane potential calculation at time t
    def calc_membrane_potential(self, t, psp):
        self.membrane_potential = self.bias

        for synapse in self.synapses_to_prev_layer:
            t_new = t - synapse.delay
            if t_new >= 0:
                in_psp = self.is_in_PSP(t_new, synapse.input_neuron, psp)
                self.membrane_potential += synapse.weight * in_psp

    def is_in_PSP(self, t, input_neuron, psp):
        if t in psp.get(input_neuron.index, []):
            return 1
        else:
            return 0


class SNN:
    def __init__(self, snn_layers, input_spikes, delays):
        self.neurons = self._generate_neurons(snn_layers)
        self.weights_over_time = {}
        self.delays_over_time = {}
        self._generate_synapses(delays)

        self.input_spikes = input_spikes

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

                if jitter == "small":
                    jittered = spike_time + np.random.uniform(-1.0, 2.0)
                elif jitter == "medium":
                    jittered = spike_time + np.random.uniform(-2.5, 3.5)
                elif jitter == "large":
                    jittered = spike_time + np.random.uniform(-4, 4 + 1)
                else:
                    jittered = spike_time

                # round to integer
                jittered = int(jittered)

                # clip to range of 0 - 55
                jittered = min(max(0, jittered), t_star - 5)
                jittered_input_spikes[i].append(jittered)

        return jittered_input_spikes

    def _reset(self, time_steps):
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
            t: [] for t in range(time_steps)
        }

        # reset spiking output neuron
        self.spiking_output_neuron = None

    def _record_weights_and_delays(self):
        for i, output_neuron in enumerate(self.neurons["output"]):
            for j, synapse in enumerate(output_neuron.synapses_to_prev_layer):
                self.weights_over_time[(i, j)].append(synapse.weight)
                self.delays_over_time[(i, j)].append(synapse.delay)

    def calc_average_neuron_entropy(self, spike_probs):
        # test matrix
        # test_probs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]] # --> Best case
        # test_probs = [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]] # --> Worst case
        # prob_matrix = np.array(test_probs)

        prob_matrix = np.array(list(spike_probs.values()))
        num_patterns = prob_matrix.shape[0] # M
        num_output_neurons = prob_matrix.shape[1] # K

        # normalize the matrix
        norm_matrix = prob_matrix.copy()
        plogp = np.zeros((num_patterns, num_output_neurons))

        entropy_sum = 0
        for i in range(num_patterns):
            plogp_sum = 0
            for j in range(num_output_neurons):
                if np.sum(prob_matrix[i]) == 0:
                    norm_matrix[i][j] = 1 / num_patterns
                else:
                    norm_matrix[i][j] = prob_matrix[i][j] / np.sum(prob_matrix[i])

                if prob_matrix[i][j] == 0:
                    plogp[i][j] = 0
                else:
                    plogp[i][j] = norm_matrix[i][j] * np.log(norm_matrix[i][j])

                plogp_sum += plogp[i][j]
            entropy_sum += plogp_sum

        # calculate the average neuron entropy
        Hnrn = - entropy_sum / num_output_neurons
        print(f"Average Neuron Entropy: {Hnrn:.3f}")
        print(f"Min (Best) = 0 and Max (Worst) = {np.log(num_patterns):.3f}")

    def calc_average_pattern_entropy(self, spike_probs):
        # test matrix
        # test_probs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]] # --> Best case
        # test_probs = [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]] # --> Worst case
        # prob_matrix = np.array(test_probs)

        prob_matrix = np.array(list(spike_probs.values()))
        num_patterns = prob_matrix.shape[0]  # M
        num_output_neurons = prob_matrix.shape[1]  # K

        # normalize the matrix
        norm_matrix = prob_matrix.copy()
        plogp = np.zeros((num_patterns, num_output_neurons))

        entropy_sum = 0
        for i in range(num_patterns):
            plogp_sum = 0
            for j in range(num_output_neurons):
                if np.sum(prob_matrix[i]) == 0:
                    norm_matrix[i][j] = 1 / num_patterns
                else:
                    norm_matrix[i][j] = prob_matrix[i][j] / np.sum(prob_matrix[i])

                if prob_matrix[i][j] == 0:
                    plogp[i][j] = 0
                else:
                    plogp[i][j] = norm_matrix[i][j] * np.log(norm_matrix[i][j])

                plogp_sum += plogp[i][j]
            entropy_sum += plogp_sum

        # calculate the average pattern entropy
        Hpat = - entropy_sum / num_patterns
        print(f"Average Pattern Entropy: {Hpat:.3f}")
        print(f"Min (Best) = 0 and Max (Worst) = {np.log(num_output_neurons):.3f}")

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

    def _plot_spikes_and_psp(self, time_steps):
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

        plt.xlim(0, time_steps)
        plt.xlabel("Time Step in ms")
        plt.ylabel("Neurons")
        plt.title(f"Spikes and PSP Over Time in Iteration {iteration}")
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

    # plot membrane potentials for each output neuron
    def _plot_output_membrane_potentials(self, time_steps):
        plt.figure(figsize=(12, 8))

        for i, potentials in self.output_membrane_potentials.items():
            plt.plot(range(time_steps), potentials, label=f"Output Neuron {i + 1}", drawstyle="steps-post")

        plt.title(f"Membrane Potentials of Output Neurons Over Time, Iteration: {iteration}")
        plt.xlabel("Time Step in ms")
        plt.ylabel("Membrane Potential (u_k(t))")
        plt.legend(title="Output Neurons")
        plt.grid(True)
        plt.show()

    def plot_weights(self):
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
        print("input spike times")
        for i in range(len(self.spike_times["input"])):
            print(f"\tneuron {i + 1}: {self.spike_times['input'][i]}")

        print("post synaptic potentials of input neurons")
        for i in range(len(self.post_synaptic_potentials)):
            print(f"\tneuron {i + 1}: {self.post_synaptic_potentials[i]}")

        print("output spike times")
        for i in range(len(self.spike_times["output"])):
            print(f"\tneuron {i + 1}: {self.spike_times['output'][i]}")


    def run(self, time_steps, t_star, input_spike_pattern=None, jitter=None):
        # input spike pattern per iteration
        if input_spike_pattern is not None:
            original_spikes = input_spike_pattern
        else:
            original_spikes = self.input_spikes

        # add random jitter to input spikes
        if jitter:
            self.input_spikes = self._add_jitter_to_input_spikes(original_spikes, jitter, t_star)
        else:
            self.input_spikes = original_spikes


        self._reset(time_steps)

        for t in range(time_steps):

            self._generate_input_spikes(t)

            for i, neuron in enumerate(self.neurons["output"]):
                neuron.calc_membrane_potential(t, self.post_synaptic_potentials)
                self.output_membrane_potentials[i].append(neuron.membrane_potential)

            if t == t_star:
                self._calc_spike_probabilities(t)
                self._select_output_neuron_to_spike(t)

                if self.spiking_output_neuron is not None:
                    self._learn_weights(t)
                    # TODO leave out/in bias learning?
                    # self._learn_bias(t)
                    self._learn_delays(t)

                # self._print_results_at_time(t)

        self._record_weights_and_delays()

        first_interval = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        medium_interval = [0, 10, 30, 60, 100, 150, 200, 300, 400, 500]
        whole_interval = [0, 10, 20, 30, 40, 50, 100, 200, 500, 600]
        switching_interval = [0, 1, 10, 11, 50, 51, 100, 101, 200, 201, 300, 301, 400, 401, 500, 501]

        if iteration in switching_interval:
            # self._plot_spikes(time_steps)
            self._plot_spikes_and_psp(time_steps)
            # self._plot_output_membrane_potentials(time_steps)
            # self._print_results()
            # self._print_spikes_and_psp()

        # TODO: plot last iterations of each pattern
        if iteration == training_iterations - 1 or iteration == training_iterations - 2:
            self._plot_spikes_and_psp(time_steps)
            self._print_results_at_time(t_star)



if __name__ == "__main__":
    num_patterns = 10
    # final should work with 50, output >= patterns
    #layers = {"input": 50, "output": 40}
    layers = {"input": 50, "output": 30}

    # spacially distributed input spikes
    include_silent_patterns = True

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
                    pattern[i] = [np.random.randint(0, 55)]
                else:
                    # no input spike
                    pattern[i] = []
        else:
            # all random input spikes
            for i in range(layers["input"]):
                pattern[i] = [np.random.randint(0, 55)]

        patterns.append(pattern)


    # 2 fixed input spikes
    # input_spikes = {0: [10], 1: [25], 2: [40]}
    # patterns[0] = input_spikes
    # input_spikes2 = {0: [10], 1: [10], 2: [10]}
    # patterns[1] = input_spikes2

    print("Input Patterns:")
    for _ in range(num_patterns):
        print(patterns[_])

    # random delays for synapses
    delays = np.random.randint(0, 20, (layers["input"], layers["output"])).tolist()

    snn = SNN(layers, patterns[0], delays)

    simulation_time = 80
    t_star = 60

    # TODO: long training iterations (10000) for many output neurons
    training_iterations = 5000
    # training_iterations = 50000 (should be enough for 10 patterns, 50 input neurons, 40 output neurons)

    spike_probs_per_pattern = {i: [] for i in range(num_patterns)}

    for iteration in range(training_iterations):
        # print(f"\n=== Training Iteration {iteration} ===")

        # select a random pattern
        if len(patterns) == 1:
            pattern_index = 0
        else:
            pattern_index = np.random.randint(0, num_patterns)

        input_spike_pattern = patterns[pattern_index]

        snn.run(simulation_time, t_star, input_spike_pattern=input_spike_pattern, jitter=None)

        # save final spike probabilities for each pattern
        spike_probs_per_pattern[pattern_index].append(snn.spike_probabilities[t_star])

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

