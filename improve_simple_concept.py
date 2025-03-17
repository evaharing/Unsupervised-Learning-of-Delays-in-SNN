import matplotlib.pyplot as plt
import numpy as np


class Synapse:
    def __init__(self, input_neuron, output_neuron, weight, delay):
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron
        self.weight = weight
        self.delay = delay

class Neuron:
    def __init__(self):
        self.synapses_to_next_layer = []
        self.synapses_to_prev_layer = []

        self.membrane_potential = 0
        self.bias = 0
        self.membrane_time = 10
        self.spike_duration = 0
        self.spike_time = -1

    # hold spike for 10 ms
    def maintain_spike_duration(self):
        if self.spike_duration > 0:
            self.spike_duration -= 1
            if self.spike_duration == 0:
                self.membrane_potential = 0

    # membrane potential calculation at time t
    def calc_membrane_potential(self, t):
        self.membrane_potential = self.bias

        for synapse in self.synapses_to_prev_layer:
            spike_time = t - synapse.delay
            if spike_time >= 0:
                self.membrane_potential += synapse.weight * synapse.input_neuron.spike_occurred_at_time(spike_time)

    # return if neuron spiked at time t
    def spike_occurred_at_time(self, t):
        # no spike occurred
        if self.spike_time == -1:
            return 0
        return 1 if (self.spike_time <= t < self.spike_time + self.membrane_time) else 0


class SNN:
    def __init__(self, snn_layers):
        self.neurons = {name: [Neuron() for _ in range(size)] for name, size in snn_layers.items()}
        self._generate_synapses()

    def _generate_synapses(self):
        input_neurons = self.neurons["input"]
        output_neurons = self.neurons["output"]

        # fixed delays for synapses
        delays = [[10, 30, 17], [15, 15, 15]]

        # no delays for input neurons
        # delays = [[0, 0, 0], [0, 0, 0]]

        # random delays for synapses
        # delays = np.random.randint(5, 20, (len(output_neurons), len(input_neurons)))

        for i, output_neuron in enumerate(output_neurons):
            for j, input_neuron in enumerate(input_neurons):
                delay = delays[i][j] if i < len(delays) and j < len(delays[i]) else 0
                weight = 0.1
                synapse = Synapse(input_neuron, output_neuron, weight, delay)

                input_neuron.synapses_to_next_layer.append(synapse)
                output_neuron.synapses_to_prev_layer.append(synapse)

    def _spike_fixed(self, t):
        spike_times = {
            0: [10],
            1: [25],
            2: [40]
        }

        for i, input_neuron in enumerate(self.neurons["input"]):
            if t in spike_times.get(i, []):
                input_neuron.spike_time = t
                input_neuron.membrane_potential = 1
                input_neuron.spike_duration = input_neuron.membrane_time

    def _select_output_neuron_to_spike(self, t):
        output_neurons = self.neurons["output"]

        # one neuron already spikes
        spiking_neurons = [i for i, neuron in enumerate(output_neurons) if neuron.spike_duration > 0]
        if len(spiking_neurons) == 1:
            membrane_potentials = np.array([neuron.membrane_potential for neuron in output_neurons])
            exp_potentials = np.exp(membrane_potentials)
            probabilities = exp_potentials / np.sum(exp_potentials)

            return spiking_neurons[0], probabilities

        membrane_potentials = np.array([neuron.membrane_potential for neuron in output_neurons])

        # no neuron spikes
        if np.all(membrane_potentials <= 0):
            return None, np.zeros(len(output_neurons))

        # multinomial distribution to select output neuron to spike
        exp_potentials = np.exp(membrane_potentials)
        probabilities = exp_potentials / np.sum(exp_potentials)

        # randomly select output neuron to spike based on probabilities
        selected = np.random.choice(len(output_neurons), p=probabilities)
        for i, neuron in enumerate(output_neurons):
            if i == selected:
                neuron.spike_time = t
                neuron.spike_duration = neuron.membrane_time

        return selected, probabilities

    def _plot_postsynaptic_potentials(self, spike_activity, time_steps):
        plt.figure(figsize=(12, 6))
        layer_colors = {"input": "blue", "output": "red"}

        layer_handles = {}
        neuron_index = 0  # actual y-axis position

        input_neuron_labels = []
        output_neuron_labels = []

        # plot input spikes
        for neuron_idx, neuron_spikes in enumerate(spike_activity["input"]):
            spike_times = [t for t, s in enumerate(neuron_spikes) if s == 1]
            for spike_time in spike_times:
                plt.plot([spike_time, spike_time + 1], [neuron_index, neuron_index], color=layer_colors["input"],
                         linewidth=3)
            input_neuron_labels.append((neuron_index, f"Input {neuron_idx + 1}"))
            neuron_index += 1

        # plot output spikes
        for neuron_idx, neuron_spikes in enumerate(spike_activity["output"]):
            spike_times = [t for t, s in enumerate(neuron_spikes) if s == 1]
            for spike_time in spike_times:
                plt.plot([spike_time, spike_time + 1], [neuron_index, neuron_index], color=layer_colors["output"],
                         linewidth=3)
            output_neuron_labels.append((neuron_index, f"Output {neuron_idx + 1}"))
            neuron_index += 1

        layer_handles["input"] = plt.Line2D([0], [0], color=layer_colors["input"], linewidth=2,
                                            label=f"Input Layer ({len(input_neuron_labels)} neurons)")
        layer_handles["output"] = plt.Line2D([0], [0], color=layer_colors["output"], linewidth=2,
                                             label=f"Output Layer ({len(output_neuron_labels)} neurons)")

        plt.xlabel("Time Step")
        plt.ylabel("Neurons")
        plt.title("Postsynaptic Potential of Neurons Over Time")

        # custom y-labels
        y_ticks, y_labels = zip(*(input_neuron_labels + output_neuron_labels))
        plt.yticks(y_ticks, y_labels)

        plt.xticks(range(0, time_steps + 1, max(1, time_steps // 8)))
        plt.xlim(0, time_steps)
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.legend(handles=layer_handles.values(), title="Layers", loc="upper right")
        plt.show()

    def _plot_output_membrane_potentials(self, output_membrane_potentials, time_steps):
        # Plot the membrane potentials for each output neuron
        plt.figure(figsize=(12, 8))

        for i, potentials in output_membrane_potentials.items():
            plt.plot(range(time_steps), potentials, label=f"Output Neuron {i + 1}", drawstyle="steps-post")

        plt.title("Membrane Potentials of Output Neurons Over Time")
        plt.xlabel("Time Step")
        plt.ylabel("Membrane Potential (u_k(t))")
        plt.legend(title="Output Neurons")
        plt.grid(True)
        plt.show()

    def _print_results_at_time(self, t, output_membrane_potentials, spiking_output_neuron, probabilities):
        print(f"Results at time Step: {t}\n" + "=" * 30)

        for i, potential in output_membrane_potentials.items():
            print(f"Output Neuron {i + 1}: Membrane Potential = {potential[t]:.4f}")

        if spiking_output_neuron is not None:
            print(f"Neuron {spiking_output_neuron + 1} selected to fire.")
        else:
            print("No neuron selected to fire at this time.")

        if probabilities is not None:
            for i, prob in enumerate(probabilities):
                print(f"Output Neuron {i + 1}: Spiking Probability = {prob:.4f}")

        print("=" * 40 + "\n")

    def _print_results(self):
        print("Final Results:\n" + "=" * 30)
        print("Final Bias Values:")
        print("-" * 20)
        for layer_name, neurons in self.neurons.items():
            biases = [neuron.bias for neuron in neurons]
            print(f"{layer_name.capitalize()} Layer: {dict(enumerate(biases, start=1))}")

        print("\nFinal Synaptic Weights and Delays:")
        print("-" * 20)
        for layer_name, neurons in self.neurons.items():
            for neuron_idx, neuron in enumerate(neurons, start=1):
                weights = dict(enumerate([synapse.weight for synapse in neuron.synapses_to_next_layer], start=1))
                delays = dict(enumerate([synapse.delay for synapse in neuron.synapses_to_next_layer], start=1))

                if weights:
                    print(f"{layer_name.capitalize()} Neuron {neuron_idx}:")
                    print(f"  Weights: {weights}")
                    print(f"  Delays:  {delays}")

        print("=" * 30)

    def run(self, time_steps):
        spike_activity = {
            "input": [[] for _ in self.neurons["input"]],
            "output": [[] for _ in self.neurons["output"]]
        }

        output_membrane_potentials = {i: [] for i in range(len(self.neurons["output"]))}

        for t in range(time_steps):
            self._spike_fixed(t)

            for i, neuron in enumerate(self.neurons["input"]):
                spike_activity["input"][i].append(neuron.spike_occurred_at_time(t))
                neuron.maintain_spike_duration()

            for i, neuron in enumerate(self.neurons["output"]):
                neuron.calc_membrane_potential(t)
                output_membrane_potentials[i].append(neuron.membrane_potential)
                neuron.maintain_spike_duration()

            spiking_output_neuron, probabilities = self._select_output_neuron_to_spike(t)

            for i, neuron in enumerate(self.neurons["output"]):
                spike_activity["output"][i].append(neuron.spike_occurred_at_time(t))

            if t == t_star:
                self._print_results_at_time(t, output_membrane_potentials, spiking_output_neuron, probabilities)


        self._plot_postsynaptic_potentials(spike_activity, time_steps)
        self._plot_output_membrane_potentials(output_membrane_potentials, time_steps)
        self._print_results()


if __name__ == "__main__":
    layers = {"input": 3, "output": 2}
    snn = SNN(layers)

    t_star = 60
    T = 80
    snn.run(T)