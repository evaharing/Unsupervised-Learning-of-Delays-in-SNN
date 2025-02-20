import random
import matplotlib.pyplot as plt

class Synapse:
    def __init__(self, weight, input_neuron, output_neuron, delay=0):
        self.weight = weight
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron
        self.delay = delay

class Neuron:
    def __init__(self, threshold, reset_value, bias=0):
        self.next_neurons = []
        self.previous_neurons = []
        self.synapses_to_next_layer = []
        self.synapses_to_prev_layer = []

        self.threshold = threshold
        self.reset_value = reset_value
        self.membrane_potential = 0
        self.bias = bias
        self.membrane_time = 10
        self.spike_duration = 0
        self.spike_occurred = 0
        self.spike_time = -1
        self.last_spike_time = -1

    def generate_input_spike(self, t):
        # maintain spike for 10 ms
        if self.spike_duration > 0:
            self.spike_duration -= 1
            # reset neuron
            if self.spike_duration == 0:
                self.membrane_potential = self.reset_value
                self.spike_occurred = 0
            # continue spike
            return 1

        # 10% chance of firing
        if random.uniform(0, 1) < 0.01:
            self.spike_time = t
            self.spike_duration = self.membrane_time
            self.spike_occurred = 1
            return 1

        self.spike_occurred = 0
        return 0

    # check if neuron spikes at time t
    def check_and_spike(self, t):
        # check if neuron spikes and maintain in spike for 10ms
        if self.spike_duration > 0:
            # reduce spike duration
            self.spike_duration -= 1
            # reset neuron
            if self.spike_duration == 0:
                self.membrane_potential = self.reset_value
                self.spike_occurred = 0
            # continue spike
            return 1

        # check if the neuron spikes at time t
        if self.membrane_potential >= self.threshold:
            self.spike_time = t
            self.membrane_potential = self.reset_value  # Reset membrane potential after spike
            self.spike_duration = self.membrane_time    # set duration to 10 ms membrane time
            self.spike_occurred = 1
            return 1

        self.spike_occurred = 0
        return 0

    def calc_membrane_potential(self, t):
        membrane_potential = self.bias

        for synapse in self.synapses_to_prev_layer:
            # delay the spike
            spike_time = t - synapse.delay
            if spike_time >= 0:
                membrane_potential += synapse.weight * synapse.input_neuron.spike_occurred_at_time(spike_time)

        self.membrane_potential = membrane_potential

    # return if neuron spiked at time t
    def spike_occurred_at_time(self, t):
        return 1 if self.spike_time <= t and (self.spike_duration > 0) else 0

# collection of neurons
class Layer:
    def __init__(self, size, threshold=1.0, reset_value=0.0):
        self.neurons = [Neuron(threshold, reset_value) for _ in range(size)]

    def calc_layer_membrane_potential(self, t):
        for neuron in self.neurons:
            neuron.calc_membrane_potential(t)

    def get_spikes_in_layer(self, t):
        return [neuron.check_and_spike(t) for neuron in self.neurons]

class SNN:
    def __init__(self, layers):
        self.layers = {name: Layer(size) for name, size in layers.items()}

        self.fill_SNN()

    # bidirectional synapses between input and output neurons
    def fill_SNN(self):
        layer_names = list(self.layers.keys())

        for i in range(len(layer_names) - 1):
            current_layer_neurons = self.layers[layer_names[i]].neurons
            next_layer_neurons = self.layers[layer_names[i + 1]].neurons

            for input_neuron in current_layer_neurons:
                for output_neuron in next_layer_neurons:
                    delay = 0
                    synapse = Synapse(random.uniform(0, 1), input_neuron, output_neuron, delay)
    
                    # Forward connection (input -> output)
                    input_neuron.synapses_to_next_layer.append(synapse)
                    input_neuron.next_neurons.append(output_neuron)
    
                    # Backward connection (output <- input)
                    output_neuron.synapses_to_prev_layer.append(synapse)
                    output_neuron.previous_neurons.append(input_neuron)


    #def fire_output_neuron(self, t):
    #    # multinomial distribution to decide which output neuron fires
    #    exp_membrane_potentials = [np.exp(neuron.membrane_potential) for neuron in self.output_neurons]
    #    sum_exp = sum(exp_membrane_potentials)
    #    probabilities = [exp_mp / sum_exp for exp_mp in exp_membrane_potentials]
#
    #    # Use multinomial distribution to decide which neuron fires
    #    chosen_neuron_idx = np.random.choice(len(self.output_neurons), p=probabilities)
    #    self.output_neurons[chosen_neuron_idx].spike_occurred = 1  # Mark the chosen neuron as having spiked



    # Simulate the SNN for a given number of time steps
    def run(self, time_steps=100):
        # Create spike tracking for all neurons in all layers
        spikes_over_time = {layer_name: [[] for _ in layer.neurons] for layer_name, layer in self.layers.items()}

        for t in range(time_steps):
            # Step 1: Generate input spikes
            for i, input_neuron in enumerate(self.layers["input"].neurons):
                spike = input_neuron.generate_input_spike(t)
                input_neuron.spike_occurred = spike  # Store spike state
                spikes_over_time["input"][i].append(spike)

            # Step 2: Process each layer in order (except input)
            layer_names = list(self.layers.keys())[1:]  # Exclude "input" layer
            for layer_name in layer_names:
                layer = self.layers[layer_name]

                # Compute membrane potentials
                for neuron in layer.neurons:
                    neuron.calc_membrane_potential(t)

                # Check for spiking
                for neuron in layer.neurons:
                    neuron.check_and_spike(t)

                # Store spike activity
                for i, neuron in enumerate(layer.neurons):
                    spikes_over_time[layer_name][i].append(neuron.spike_occurred)
                    neuron.spike_occurred = 0  # Reset for next time step

        # Plot results
        self.plot_spikes(spikes_over_time, time_steps)

    # Plot the spike trains of all neurons over time
    def plot_spikes(self, spikes_over_time, time_steps):
        plt.figure(figsize=(12, 6))

        layer_colors = {
            "input": "blue",
            "output": "red"
        }
        hidden_colors = ["green", "purple", "orange", "cyan"]

        # Assign unique colors to hidden layers dynamically
        hidden_layer_names = [name for name in self.layers.keys() if "hidden" in name]
        for i, layer_name in enumerate(hidden_layer_names):
            layer_colors[layer_name] = hidden_colors[i % len(hidden_colors)]

        layer_handles = {}
        neuron_index = 0  # Tracks global neuron index for the y-axis
        for layer_name, spikes in spikes_over_time.items():
            color = layer_colors.get(layer_name, "black")  # Default color if unknown layer

            for neuron_idx, neuron_spikes in enumerate(spikes):
                spike_times = [t for t, s in enumerate(neuron_spikes) if s == 1]

                # spikes as horizontal lines
                for spike_time in spike_times:
                    plt.plot([spike_time, spike_time + 1], [neuron_index, neuron_index], color=color, linewidth=3)

                neuron_index += 1

            # legend for each layer
            if layer_name not in layer_handles:
                layer_handles[layer_name] = plt.Line2D([0], [0], color=color, linewidth=2,
                                                       label=layer_name.capitalize())

        plt.xlabel("Time Step")
        plt.ylabel("Neuron Index (by layer)")
        plt.title("Spike Train of Neurons Over Time")
        plt.yticks(range(neuron_index))
        plt.xticks(range(0, time_steps + 1, max(1, time_steps // 10)))
        plt.xlim(0, time_steps)
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.grid(axis="y", linestyle="--", alpha=0.7)

        # Add the legend with layer colors
        plt.legend(handles=layer_handles.values(), title="Layers", loc="upper right")

        plt.show()


# Simulation Parameters
def fill_simulation_parameters(input_size=4, hidden_amount=0, hidden_size=0, output_size=2, timeframe=100):
    layers = {"input": input_size}
    for i in range(1, hidden_amount + 1):
        layers[f"hidden{i}"] = hidden_size
    layers["output"] = output_size
    return layers


layers = fill_simulation_parameters()

# Network Initialization
snn = SNN(layers)

snn.run()
