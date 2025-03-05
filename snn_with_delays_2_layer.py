import matplotlib.pyplot as plt
import numpy as np
from enum import Enum, auto

membrane_time = 10

class Synapse:
    def __init__(self, weight, input_neuron, output_neuron, delay):
        self.weight = weight
        self.delay = delay
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron

    def update_weight(self, eta):
        # pre and post neuron spiked
        if self.input_neuron.spike_occurred and self.output_neuron.spike_occurred:
            self.weight += eta * (np.exp(-self.weight) - 1)

        # only post neuron spiked
        elif not self.input_neuron.spike_occurred and self.output_neuron.spike_occurred:
            self.weight -= eta

        # no neuron spiked do nothing (delta_wki = 0)
        # if not self.output_neuron.spike_occurred:
        #     self.weight += 0

        # clip weight
        self.weight = np.clip(self.weight, 0, 1)

        # prevent complete decay of weight
        self.weight = max(self.weight, 0.01)

    def update_delay(self, eta_increase, eta_decrease):
        # no update if no spike occurred
        if not self.input_neuron.spike_occurred or not self.output_neuron.spike_occurred:
            return

        # t_i
        last_pre_synaptic_spike = self.input_neuron.spike_time
        # t_*
        last_post_synaptic_spike = self.output_neuron.spike_time

        threshold_time = last_post_synaptic_spike - membrane_time / 2

        # increase or decrease delay based on pre and post synaptic spike times
        if last_pre_synaptic_spike < threshold_time and self.output_neuron.spike_occurred:
            self.delay += eta_increase
        elif last_pre_synaptic_spike > threshold_time and self.output_neuron.spike_occurred:
            self.delay -= eta_decrease

        # clip delay
        self.delay = np.clip(self.delay, 0, 10)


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

    def generate_random_input_spikes(self, t):
        # maintain spike for 10 ms
        if self.spike_duration > 0:
            self.spike_duration -= 1
            # reset neuron
            if self.spike_duration == 0:
                self.membrane_potential = self.reset_value
                self.spike_occurred = False
            # continue spike
            return 1

        # generate spike if no ongoing spike
        if np.random.uniform(0, 1) < 0.01:
            self.spike_time = t
            self.membrane_potential = self.threshold
            self.spike_duration = self.membrane_time
            self.spike_occurred = True
            return 1

        self.spike_occurred = False
        return 0

    # check if neuron spikes at time t
    def process_spike_event(self, t, eta, eta_increase, eta_decrease):
        # spike output neuron for 10ms after spiking
        if self.spike_duration > 0:
            # output neurons maintain spike for 10 ms
            self.spike_duration -= 1
            if self.spike_duration == 0:
                self.membrane_potential = self.reset_value
                self.spike_occurred = False
            return

        if self.is_output:
            self.spike_occurred = False
            return

        # check if the neuron spikes at time t
        if self.membrane_potential >= self.threshold:
            self.spike_time = t
            # reset membrane potential after spike
            self.membrane_potential = self.reset_value
            # set duration to 10 ms membrane time
            self.spike_duration = self.membrane_time
            self.spike_occurred = True

            # update incoming synapse weights
            for synapse in self.synapses_to_prev_layer:
                synapse.update_weight(eta)
                synapse.update_delay(eta_increase, eta_decrease)

            # update bias
            self.update_bias(eta)

            return

        self.spike_occurred = False
        return

    def calc_membrane_potential(self, t):
        self.membrane_potential = self.bias

        for synapse in self.synapses_to_prev_layer:
            # delay the spike
            spike_time = t - synapse.delay
            if spike_time >= 0:
                self.membrane_potential += synapse.weight * synapse.input_neuron.spike_occurred_at_time(spike_time)

    # return if neuron spiked at time t
    def spike_occurred_at_time(self, t):
        return 1 if (self.spike_time <= t < self.spike_time + self.membrane_time) else 0

    def update_bias(self, eta):
        if self.spike_occurred:
            self.bias += eta * (np.exp(-self.bias) - 1)

        # if no spike occurred do nothing (delta_bias = 0)
        # if not self.spike_occurred:
        #     self.bias += 0

        self.bias = np.clip(self.bias, 0, 1)

class SNN:
    class InputSpikeMode(Enum):
        RANDOM = auto()
        FIXED = auto()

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

        for i, output_neuron in enumerate(output_neurons):
            for j, input_neuron in enumerate(input_neurons):
                delay = predefined_delays[i][j] if i < len(predefined_delays) and j < len(predefined_delays[i]) else 0

                synapse = Synapse(0.1, input_neuron, output_neuron, delay)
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

    def generate_input_spikes(self, t, spike_mode):
        if spike_mode == SNN.InputSpikeMode.RANDOM:
            for neuron in self.neurons["input"]:
                neuron.generate_random_input_spikes(t)
        elif spike_mode == SNN.InputSpikeMode.FIXED:
            self._spike_fixed(t)
        else:
            raise ValueError("Unknown input spike mode")

    def _select_output_neuron_to_spike(self):
        output_neurons = self.neurons["output"]
        if sum(neuron.spike_duration > 0 for neuron in output_neurons) == 1:
            return
        membrane_potentials = np.array([neuron.membrane_potential for neuron in output_neurons])
        if np.all(membrane_potentials <= 0):
            for neuron in output_neurons:
                neuron.spike_occurred = False
            return
        exp_potentials = np.exp(membrane_potentials)
        probability = exp_potentials / np.sum(exp_potentials)
        fired_neuron = np.random.choice(len(output_neurons), p=probability)
        for i, neuron in enumerate(output_neurons):
            neuron.spike_occurred = True if i == fired_neuron else 0
            if neuron.spike_occurred:
                neuron.spike_duration = neuron.membrane_time

    def _plot_spikes(self, spikes_over_time, time_steps):
        plt.figure(figsize=(12, 6))
        layer_colors = {"input": "blue", "output": "red"}


        layer_handles = {}
        neuron_index = 0
        for layer_name in ["input", "output"]:
            color = layer_colors[layer_name]
            spikes = spikes_over_time[layer_name]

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
        plt.title("Spike Train of Neurons Over Time")
        plt.yticks(range(neuron_index))
        plt.xticks(range(0, time_steps + 1, max(1, time_steps // 10)))
        plt.xlim(0, time_steps)
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.legend(handles=layer_handles.values(), title="Layers", loc="upper right")
        plt.show()

    def _print_results(self, output_spike_times):
        print("Final Results:\n" + "=" * 30)
        print("\nFinal Bias Values:")
        for layer_name, neurons in self.neurons.items():
            print(f"{layer_name.capitalize()} Layer: {[neuron.bias for neuron in neurons]}")

        print("\nFinal Synaptic Weights and Delays:")
        for layer_name, neurons in self.neurons.items():
            for neuron_idx, neuron in enumerate(neurons):
                weights = [synapse.weight for synapse in neuron.synapses_to_prev_layer]
                delays = [synapse.delay for synapse in neuron.synapses_to_prev_layer]

                if weights:
                    print(f"{layer_name.capitalize()} Neuron {neuron_idx}:")
                    print(f"  Weights: {weights}")
                    print(f"  Delays:  {delays}")
        print("\nOutput neuron spike times:")
        for neuron_idx, spikes in output_spike_times.items():
            print(f"Neuron {neuron_idx}: {spikes}")
        print("=" * 30)

    def run(self, time_steps, spike_mode=InputSpikeMode.RANDOM, eta=0.1, eta_increase=0.1, eta_decrease=0.1):
        spikes_over_time = {layer_name: [[] for _ in neurons] for layer_name, neurons in self.neurons.items()}
        output_spike_times = {i: [] for i in range(len(self.neurons["output"]))}
        first_input_spike_occurred = False
        for t in range(time_steps):
            self.generate_input_spikes(t, spike_mode)
            for i, input_neuron in enumerate(self.neurons["input"]):
                spikes_over_time["input"][i].append(input_neuron.spike_occurred)

            if not first_input_spike_occurred and any(
                    neuron.spike_occurred for neuron in self.neurons["input"]):
                first_input_spike_occurred = True

            layer_names = list(self.neurons.keys())[1:]
            for layer_name in layer_names:
                neurons = self.neurons[layer_name]
                if first_input_spike_occurred:
                    for neuron in neurons:
                        neuron.calc_membrane_potential(t)
                    for neuron in neurons:
                        neuron.process_spike_event(t, eta, eta_increase, eta_decrease)
                    if layer_name == "output":
                        self._select_output_neuron_to_spike()
                for i, neuron in enumerate(neurons):
                    spikes_over_time[layer_name][i].append(neuron.spike_occurred)
            for i, neuron in enumerate(self.neurons["output"]):
                if neuron.spike_occurred:
                    output_spike_times[i].append(t)

        self._plot_spikes(spikes_over_time, time_steps)
        self._print_results(output_spike_times)

def fill_simulation_parameters(input_size, output_size):
    snn_layers = {"input": input_size, "output": output_size}
    return snn_layers

if __name__ == "__main__":
    layers = fill_simulation_parameters(3, 2)
    snn = SNN(layers)
    snn.run(80, SNN.InputSpikeMode.FIXED, 0.1, 0.1, 0.1)