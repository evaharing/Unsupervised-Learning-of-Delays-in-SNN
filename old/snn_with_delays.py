import matplotlib.pyplot as plt
import numpy as np
from enum import Enum, auto

membrane_time = 10

class Synapse:
    def __init__(self, weight, input_neuron, output_neuron, delay=0):
        # assert 0 <= weight <= 1, "Weight must be between 0 and 1"
        # assert 10 >= delay, "Delay must be <= 10 ms"

        self.weight = weight
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron
        self.delay = delay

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
        if self.input_neuron.spike_occurred == False or self.output_neuron.spike_occurred == False:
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
        # random bias
        self.bias = np.random.uniform(-0.1, 0.1)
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

        # TODO ask prof about this
        else:
            # If no spike occurred, try another form of gradual bias update
            self.bias += eta * (np.exp(-self.bias) - 1) * 0.1  # Gradual update when no spike

        self.bias = np.clip(self.bias, 0, 1)


# collection of neurons
class Layer:
    def __init__(self, size, threshold=1.0, reset_value=0.0):
        self.neurons = [Neuron(threshold, reset_value) for _ in range(size)]

class SNN:
    class InputSpikeMode(Enum):
        RANDOM = auto()
        FIXED_INTERVALS = auto()

    def __init__(self, snn_layers):
        self.layers = {name: Layer(size) for name, size in snn_layers.items()}

        self._fill_SNN()

        for neuron in self.layers["output"].neurons:
            neuron.is_output = True


    # bidirectional synapses between input and output neurons
    def _fill_SNN(self):
        layer_names = list(self.layers.keys())

        for i in range(len(layer_names) - 1):
            current_layer_neurons = self.layers[layer_names[i]].neurons
            next_layer_neurons = self.layers[layer_names[i + 1]].neurons

            for input_neuron in current_layer_neurons:
                for output_neuron in next_layer_neurons:
                    weight = np.random.normal(0, 1)
                    synapse = Synapse(weight, input_neuron, output_neuron)
    
                    # forward connection (input -> output)
                    input_neuron.synapses_to_next_layer.append(synapse)
    
                    # backward connection (output <- input)
                    output_neuron.synapses_to_prev_layer.append(synapse)

    def _generate_fixed_interval_input_spikes(self, t):
        for i, input_neuron in enumerate(self.layers["input"].neurons):
            # only the first neuron spikes
            if i == 0:
                if input_neuron.spike_duration > 0:
                    input_neuron.spike_duration -= 1
                    if input_neuron.spike_duration == 0:
                        input_neuron.membrane_potential = input_neuron.reset_value
                        input_neuron.spike_occurred = False
                    continue

                # spike every 10 ms
                if t % 10 == 0:
                    input_neuron.spike_time = t
                    input_neuron.membrane_potential = input_neuron.threshold
                    input_neuron.spike_duration = input_neuron.membrane_time
                    input_neuron.spike_occurred = True
            else:
                input_neuron.spike_occurred = False

    def generate_input_spikes(self, t, spike_mode):
        if spike_mode == SNN.InputSpikeMode.RANDOM:
            for neuron in self.layers["input"].neurons:
                neuron.generate_random_input_spikes(t)
        elif spike_mode == SNN.InputSpikeMode.FIXED_INTERVALS:
            self._generate_fixed_interval_input_spikes(t)
        else:
            raise ValueError("Unknown input spike mode")

    # select 1 output neuron to fire
    def _select_output_neuron_to_spike(self):
        output_neurons = self.layers["output"].neurons

        # early return if 1 output neuron currently fires
        if sum(neuron.spike_duration > 0 for neuron in output_neurons) == 1:
            return

        membrane_potentials = np.array([neuron.membrane_potential for neuron in output_neurons])

        # if all membrane potentials are below threshold, no neuron fires
        if np.all(membrane_potentials <= 0):
            for neuron in output_neurons:
                neuron.spike_occurred = False
            return

        # exponential membrane potentials
        exp_potentials = np.exp(membrane_potentials)
        probability = exp_potentials / np.sum(exp_potentials)

        # select 1 output neuron to fire
        fired_neuron = np.random.choice(len(output_neurons), p=probability)

        # set only the chosen neuron to fire
        for i, neuron in enumerate(output_neurons):
            neuron.spike_occurred = True if i == fired_neuron else 0
            if neuron.spike_occurred:
                neuron.spike_duration = neuron.membrane_time

    # plot the spike trains of all neurons over time
    def _plot_spikes(self, spikes_over_time, time_steps):
        plt.figure(figsize=(12, 6))

        layer_colors = {
            "input": "blue",
            "output": "red"
        }
        hidden_colors = ["green", "purple", "orange", "cyan"]

        # assign unique colors to hidden layers dynamically
        hidden_layer_names = [name for name in self.layers.keys() if "hidden" in name]
        for i, layer_name in enumerate(hidden_layer_names):
            layer_colors[layer_name] = hidden_colors[i % len(hidden_colors)]

        layer_handles = {}
        neuron_index = 0  # tracks global neuron index for the y-axis
        for layer_name, spikes in spikes_over_time.items():
            color = layer_colors.get(layer_name, "black")  # default color if unknown layer

            for neuron_idx, neuron_spikes in enumerate(spikes):
                spike_times = [t for t, s in enumerate(neuron_spikes) if s == 1]

                # spikes as horizontal lines
                for spike_time in spike_times:
                    plt.plot([spike_time, spike_time + 1], [neuron_index, neuron_index], color=color, linewidth=3)

                neuron_index += 1

            num_neurons = len(self.layers[layer_name].neurons)
            # legend for each layer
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
        print("\nFinal Results:\n" + "=" * 30)

        # Print final bias values for all neurons
        print("\nFinal Bias Values:")
        for layer_name, layer in self.layers.items():
            print(f"{layer_name.capitalize()} Layer: {[neuron.bias for neuron in layer.neurons]}")

        # Print final synaptic weights
        print("\nFinal Synaptic Weights:")
        for layer_name, layer in self.layers.items():
            for neuron_idx, neuron in enumerate(layer.neurons):
                weights = [synapse.weight for synapse in neuron.synapses_to_next_layer]
                if weights:
                    print(f"{layer_name.capitalize()} Neuron {neuron_idx}: {weights}")

        # Print output neuron spike times
        print("\nOutput neuron spike times:")
        for neuron_idx, spikes in output_spike_times.items():
            print(f"Neuron {neuron_idx}: {spikes}")

        print("=" * 30)

    def run(self, time_steps, spike_mode=InputSpikeMode.RANDOM, eta=0.1, eta_increase=0.1, eta_decrease=0.1):
        """
        simulate SNN for a given number of time steps

        :param time_steps: how many time steps to simulate
        :param spike_mode: how input spikes are generated
        :param eta: learning rate
        :param eta_increase: learning rate for increasing delays
        :param eta_decrease: learning rate for decreasing delays
        :return:
        """

        # spike tracking for all neurons in all layers
        spikes_over_time = {layer_name: [[] for _ in layer.neurons] for layer_name, layer in self.layers.items()}

        # track output spike times
        output_spike_times = {i: [] for i in range(len(self.layers["output"].neurons))}

        first_input_spike_occurred = False

        for t in range(time_steps):
            # generate input spikes
            self.generate_input_spikes(t, spike_mode)
            
            for i, input_neuron in enumerate(self.layers["input"].neurons):
                spikes_over_time["input"][i].append(input_neuron.spike_occurred)

            # check if first input spike occurred
            if not first_input_spike_occurred and any(neuron.spike_occurred for neuron in self.layers["input"].neurons):
                first_input_spike_occurred = True

            # process each layer in order (except input)
            layer_names = list(self.layers.keys())[1:]
            for layer_name in layer_names:
                layer = self.layers[layer_name]

                # only allow spiking after first input spike
                if first_input_spike_occurred:
                    # compute membrane potentials
                    for neuron in layer.neurons:
                        neuron.calc_membrane_potential(t)

                    # check all neurons for spiking
                    for neuron in layer.neurons:
                        neuron.process_spike_event(t, eta, eta_increase, eta_decrease)

                    # choose 1 output neuron to fire
                    if layer_name == "output":
                        self._select_output_neuron_to_spike()

                # store spike activity
                for i, neuron in enumerate(layer.neurons):
                    spikes_over_time[layer_name][i].append(neuron.spike_occurred)

            # store spike times for output neurons
            for i, neuron in enumerate(self.layers["output"].neurons):
                if neuron.spike_occurred:
                    output_spike_times[i].append(t)

        # plot results
        self._plot_spikes(spikes_over_time, time_steps)

        # print results
        self._print_results(output_spike_times)


# simulation Parameters
def fill_simulation_parameters(input_size=4, hidden_amount=0, hidden_size=0, output_size=2):
    snn_layers = {"input": input_size}
    for i in range(1, hidden_amount + 1):
        snn_layers[f"hidden{i}"] = hidden_size
    snn_layers["output"] = output_size
    return snn_layers

if __name__ == "__main__":
    layers = fill_simulation_parameters(3, 0, 0, 2)

    # Network Initialization
    snn = SNN(layers)

    snn.run(100, SNN.InputSpikeMode.RANDOM, 0.1, 1, 0.1)
