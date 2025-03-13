import matplotlib.pyplot as plt
import numpy as np


class Synapse:
    def __init__(self, input_neuron, output_neuron, weight, delay):
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron
        self.weight = weight
        self.delay = delay

class Neuron:
    def __init__(self, threshold, reset_value):
        self.synapses_to_next_layer = []
        self.synapses_to_prev_layer = []

        self.threshold = threshold
        self.reset_value = reset_value
        self.membrane_potential = reset_value
        self.bias = 0
        self.membrane_time = 10
        self.spike_duration = 0
        self.spike_occurred = False
        self.spike_time = -1
        self.is_output = False

    # hold spike for 10 ms
    def maintain_spike_duration(self):
        # spike output neuron for 10ms after spiking
        if self.spike_duration > 0:
            # output neurons maintain spike for 10 ms
            self.spike_duration -= 1
            if self.spike_duration == 0:
                self.membrane_potential = self.reset_value
                self.spike_occurred = False

    # membrane potential calculation at time t
    def calc_membrane_potential(self, t):
        self.membrane_potential = self.bias

        for synapse in self.synapses_to_prev_layer:
            spike_time = t - synapse.delay
            self.membrane_potential += synapse.weight * synapse.input_neuron.spike_occurred_at_time(spike_time)

    # return if neuron spiked at time t
    def spike_occurred_at_time(self, t):
        return 1 if (self.spike_time <= t < self.spike_time + self.membrane_time) else 0


class SNN:
    def __init__(self, snn_layers):
        self.neurons = {name: [Neuron(1.0, 0.0) for _ in range(size)] for name, size in snn_layers.items()}
        self._generate_synapses()
        for neuron in self.neurons["output"]:
            neuron.is_output = True

    def _generate_synapses(self):
        input_neurons = self.neurons["input"]
        output_neurons = self.neurons["output"]

        predefined_delays = [
            [10, 30, 17],   # Delays for output neuron 1
            [15, 15, 15]    # Delays for output neuron 2
        ]

        predefined_delays = [[0, 0, 0], [0, 0, 0]]

        for i, output_neuron in enumerate(output_neurons):
            for j, input_neuron in enumerate(input_neurons):
                delay = predefined_delays[i][j] if i < len(predefined_delays) and j < len(predefined_delays[i]) else 0
                weight = 1
                synapse = Synapse(input_neuron, output_neuron, weight, delay)

                input_neuron.synapses_to_next_layer.append(synapse)
                output_neuron.synapses_to_prev_layer.append(synapse)

    def _spike_fixed(self, t):
        for i, input_neuron in enumerate(self.neurons["input"]):
            if i == 0 and t == 10:
                input_neuron.spike_time = t
                input_neuron.membrane_potential = input_neuron.threshold
                input_neuron.spike_duration = input_neuron.membrane_time
                input_neuron.spike_occurred = True
            elif i == 1 and t == 25:
                input_neuron.spike_time = t
                input_neuron.membrane_potential = input_neuron.threshold
                input_neuron.spike_duration = input_neuron.membrane_time
                input_neuron.spike_occurred = True
            elif i == 2 and t == 40:
                input_neuron.spike_time = t
                input_neuron.membrane_potential = input_neuron.threshold
                input_neuron.spike_duration = input_neuron.membrane_time
                input_neuron.spike_occurred = True
            else:
                if input_neuron.spike_duration > 0:
                    input_neuron.spike_duration -= 1
                    if input_neuron.spike_duration == 0:
                        input_neuron.membrane_potential = input_neuron.reset_value
                        input_neuron.spike_occurred = False

    def _select_output_neuron_to_spike(self):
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
            for neuron in output_neurons:
                neuron.spike_occurred = False
            return None, np.zeros(len(output_neurons))

        # multinomial distribution to select output neuron to spike
        exp_potentials = np.exp(membrane_potentials)
        probabilities = exp_potentials / np.sum(exp_potentials)

        # randomly select output neuron to spike based on probabilities
        fired_neuron = np.random.choice(len(output_neurons), p=probabilities)
        for i, neuron in enumerate(output_neurons):
            neuron.spike_occurred = (i == fired_neuron)
            if neuron.spike_occurred:
                neuron.spike_duration = neuron.membrane_time

        return fired_neuron, probabilities

    def _plot_spikes(self, spike_activity, time_steps):
        plt.figure(figsize=(12, 6))
        layer_colors = {"input": "blue", "output": "red"}

        layer_handles = {}
        neuron_index = 0
        for layer_name in ["input", "output"]:
            color = layer_colors[layer_name]
            spikes = spike_activity[layer_name]

            for neuron_idx, neuron_spikes in enumerate(spikes):
                spike_times = [t for t, s in enumerate(neuron_spikes) if s == 1]
                for spike_time in spike_times:
                    plt.plot([spike_time, spike_time + 1], [neuron_index, neuron_index], color=color,
                             linewidth=3)
                neuron_index += 1
            num_neurons = len(self.neurons[layer_name])
            if layer_name not in layer_handles:
                layer_handles[layer_name] = plt.Line2D([0], [0], color=color, linewidth=2,
                                                       label=f"{layer_name.capitalize()} ({num_neurons} neurons)")
        plt.xlabel("Time Step")
        plt.ylabel("Neuron Index (by layer)")
        plt.title("Spikes of Neurons Over Time")
        plt.yticks(range(neuron_index))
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
            plt.plot(range(time_steps), potentials, label=f"Output Neuron {i}")

        plt.title("Membrane Potentials of Output Neurons Over Time")
        plt.xlabel("Time Step")
        plt.ylabel("Membrane Potential (u_k(t))")
        plt.legend(title="Output Neurons")
        plt.grid(True)
        plt.show()

    def _print_results_at_time(self, t, output_membrane_potentials, spiking_output_neuron, probabilities):
        print(f"Results at time Step: {t}\n" + "=" * 30)

        for i, potential in output_membrane_potentials.items():
            print(f"Output Neuron {i}: Membrane Potential = {potential[t]:.4f}")

        if spiking_output_neuron is not None:
            print(f"Neuron {spiking_output_neuron} selected to fire.")
        else:
            print("No neuron selected to fire at this time.")

        if probabilities is not None:
            for i, prob in enumerate(probabilities):
                print(f"Output Neuron {i}: Spiking Probability = {prob:.4f}")

        print("=" * 40 + "\n")

    def _print_results(self, output_spikes):
        print("Final Results:\n" + "=" * 30)
        print("\nFinal Bias Values:")
        for layer_name, neurons in self.neurons.items():
            print(f"{layer_name.capitalize()} Layer: {[neuron.bias for neuron in neurons]}")

        print("\nFinal Synaptic Weights and Delays:")
        for layer_name, neurons in self.neurons.items():
            for neuron_idx, neuron in enumerate(neurons):
                weights = [synapse.weight for synapse in neuron.synapses_to_next_layer]
                delays = [synapse.delay for synapse in neuron.synapses_to_next_layer]

                if weights:
                    print(f"{layer_name.capitalize()} Neuron {neuron_idx}:")
                    print(f"  Weights: {weights}")
                    print(f"  Delays:  {delays}")
        print("\nOutput neuron spike times:")
        for neuron_idx, spikes in output_spikes.items():
            print(f"Neuron {neuron_idx}: {spikes}")
        print("=" * 30)

    def run(self, time_steps, eta, eta_increase, eta_decrease):
        spike_activity = {
            "input": [[] for _ in self.neurons["input"]],
            "output": [[] for _ in self.neurons["output"]]
        }
        output_spikes = {i: [] for i in range(len(self.neurons["output"]))}
        output_membrane_potentials = {i: [] for i in range(len(self.neurons["output"]))}

        for t in range(time_steps):
            self._spike_fixed(t)

            for i, input_neuron in enumerate(self.neurons["input"]):
                spike_activity["input"][i].append(input_neuron.spike_occurred)

            for i, output_neuron in enumerate(self.neurons["output"]):
                output_neuron.calc_membrane_potential(t)
                output_membrane_potentials[i].append(output_neuron.membrane_potential)

            for neuron in self.neurons["output"]:
                neuron.maintain_spike_duration()

            spiking_output_neuron, probabilities = self._select_output_neuron_to_spike()

            for i, neuron in enumerate(self.neurons["output"]):
                spike_activity["output"][i].append(neuron.spike_occurred)
                if neuron.spike_occurred:
                    output_spikes[i].append(t)

            if t == t_star:
                self._print_results_at_time(t, output_membrane_potentials, spiking_output_neuron, probabilities)


        self._plot_spikes(spike_activity, time_steps)
        self._plot_output_membrane_potentials(output_membrane_potentials, time_steps)
        self._print_results(output_spikes)

if __name__ == "__main__":
    layers = {"input": 3, "output": 2}
    snn = SNN(layers)

    t_star = 60
    T = 80
    snn.run(T, 0.1, 0.1, 0.1)