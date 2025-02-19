import random
import matplotlib.pyplot as plt

T = 100
input_size = 3
output_size = 1

class Synapse:
    def __init__(self, weight, input_neuron, output_neuron):
        self.weight = weight
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron

class Neuron:
    def __init__(self, threshold, reset_value):
        self.next_neurons = []
        self.previous_neurons = []
        self.synapses_to_next_layer = []
        self.synapses_to_prev_layer = []

        self.threshold = threshold
        self.reset_value = reset_value
        self.membrane_time = 10
        self.membrane_potential = 0
        self.spike_occurred = -1
        self.spike_time = -1
        self.last_spike_time = -1

    def generate_input_spike(self, t):
        if random.uniform(0, 1) < 0.1:  # 10% chance of firing
            return 1    #Spike
        return 0        #No spike

    # check if neuron spikes at time t
    def check_and_spike(self, t):
        """ Check if the neuron spikes at time t. """
        if self.membrane_potential >= self.threshold:
            self.spike_time = t
            self.membrane_potential = self.reset_value  # Reset membrane potential after spike
            self.spike_occurred = 1  # Record spike event
        else:
            self.spike_occurred = 0  # No spike occurs

        return self.spike_occurred

    def calc_membrane_potential(self):
        spike_sum = 0
        for synapse in self.synapses_to_prev_layer:
            spike_sum += synapse.weight * synapse.input_neuron.spike_occurred # TODO add bias

        # Update membrane potential
        self.membrane_potential += spike_sum

class SNN:
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size
        self.input_neurons = [Neuron(threshold=1.0, reset_value=0.0) for _ in range(input_size)]
        self.output_neurons = [Neuron(threshold=1.0, reset_value=0.0) for _ in range(output_size)]

        self.fill_synapses()

    # bidirectional synapses between input and output neurons
    def fill_synapses(self):
        for input_neuron in self.input_neurons:
            for output_neuron in self.output_neurons:
                synapse = Synapse(random.uniform(0, 1), input_neuron, output_neuron)

                # Forward connection (input -> output)
                input_neuron.synapses_to_next_layer.append(synapse)
                input_neuron.next_neurons.append(output_neuron)

                # Backward connection (output <- input)
                output_neuron.synapses_to_prev_layer.append(synapse)
                output_neuron.previous_neurons.append(input_neuron)

    # Run the simulation
    def run(self, time_steps=100):
        """ Simulate the network over time. """
        spikes_over_time = {i: [] for i in range(self.input_size + self.output_size)}

        for t in range(time_steps):
            # Step 1: Generate input spikes for each input neuron
            for i, input_neuron in enumerate(self.input_neurons):
                spike = input_neuron.generate_input_spike(t)
                input_neuron.spike_occurred = spike  # Store the spike in the neuron
                spikes_over_time[i].append(spike)  # Append only once

            # Step 2: Calculate membrane potential for all neurons
            for neuron in self.output_neurons:
                neuron.calc_membrane_potential()

            # Step 3: Check for spikes in output neurons
            for i, neuron in enumerate(self.output_neurons, start=self.input_size):
                spike_occurred = neuron.check_and_spike(t)
                spikes_over_time[i].append(spike_occurred)  # Append only once

        # Plot the spikes
        self.plot_spikes(spikes_over_time, time_steps)

    def plot_spikes(self, spikes_over_time, time_steps):
        """ Plot spikes for each neuron over time. """
        plt.figure(figsize=(10, 6))

        # Iterate over all neurons (input and output neurons)
        for neuron_idx, spikes in spikes_over_time.items():
            plt.plot(range(time_steps), spikes, label=f"Neuron {neuron_idx}")

        plt.xlabel('Time Step')
        plt.ylabel('Spike')
        plt.title('Spike Train of Neurons Over Time')
        plt.legend()
        plt.show()


# Network Initialization
snn = SNN(input_size, output_size)

snn.run(T)

# # Print synapse connections
# print("Forward Connections (Input -> Output):")
# for i, neuron in enumerate(snn.input_neurons):
#     for synapse in neuron.synapses_to_next_layer:
#         print(f"Input Neuron {i} -> Output Neuron: Weight = {synapse.weight}")
#
# print("Backward Connections (Output -> Input):")
# for i, neuron in enumerate(snn.output_neurons):
#     for synapse in neuron.synapses_to_prev_layer:
#         print(f"Output Neuron {i} <- Input Neuron: Weight = {synapse.weight}")