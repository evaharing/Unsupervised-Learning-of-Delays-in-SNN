import random
import matplotlib.pyplot as plt

T = 100
input_size = 2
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
        self.membrane_potential = 0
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
            return 1                              # continue spiking

        if random.uniform(0, 1) < 0.01:      # 10% chance of firing
            self.spike_time = t
            self.spike_duration = self.membrane_time
            self.spike_occurred = 1
            return 1                               # Spike

        self.spike_occurred = 0
        return 0                                   # No spike

    # check if neuron spikes at time t
    def check_and_spike(self, t):
        # check if neuron spikes and maintain in spike for 10ms
        if self.spike_duration > 0:
            self.spike_duration -= 1     # reduce spike duration
            if self.spike_duration == 0:
                self.membrane_potential = self.reset_value
                self.spike_occurred = 0
            return 1                    # continue spike

        # check if the neuron spikes at time t
        if self.membrane_potential >= self.threshold:
            self.spike_time = t
            self.membrane_potential = self.reset_value  # Reset membrane potential after spike
            self.spike_duration = self.membrane_time    # set duration to 10 ms membrane time
            self.spike_occurred = 1
            return 1                    # spike occurred

        self.spike_occurred = 0
        return 0                        # no spike occurred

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

        # plot single spikes
        self.plot_single_neuron(spikes_over_time[0], time_steps)
        # Plot the spikes
        # self.plot_spikes(spikes_over_time, time_steps)

    def plot_single_neuron(self, spikes, time_steps):
        """ Plot spikes for each neuron over time. """
        plt.figure(figsize=(10, 6))

        # Iterate over all neurons (input and output neurons)
        for spike in spikes:
            plt.plot(range(time_steps), spikes)

        plt.xlabel('Time Step')
        plt.ylabel('Spike')
        plt.title('Spike Train of single Neuron Over Time')
        plt.legend()
        plt.show()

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
