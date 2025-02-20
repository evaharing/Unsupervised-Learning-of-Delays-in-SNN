import random
import matplotlib.pyplot as plt
import numpy as np

T = 100
input_size = 4
output_size = 2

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
                delay = 0
                synapse = Synapse(random.uniform(0, 1), input_neuron, output_neuron, delay)

                # Forward connection (input -> output)
                input_neuron.synapses_to_next_layer.append(synapse)
                input_neuron.next_neurons.append(output_neuron)

                # Backward connection (output <- input)
                output_neuron.synapses_to_prev_layer.append(synapse)
                output_neuron.previous_neurons.append(input_neuron)

    def fire_output_neuron(self, t):
        # multinomial distribution to decide which output neuron fires
        exp_membrane_potentials = [np.exp(neuron.membrane_potential) for neuron in self.output_neurons]
        sum_exp = sum(exp_membrane_potentials)
        probabilities = [exp_mp / sum_exp for exp_mp in exp_membrane_potentials]

        # Use multinomial distribution to decide which neuron fires
        chosen_neuron_idx = np.random.choice(len(self.output_neurons), p=probabilities)
        self.output_neurons[chosen_neuron_idx].spike_occurred = 1  # Mark the chosen neuron as having spiked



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
                neuron.calc_membrane_potential(t)

            for neuron in self.output_neurons:
                neuron.check_and_spike(t)

            #self.fire_output_neuron(t)

            # Step 3: Check for spikes in output neurons
            for i, neuron in enumerate(self.output_neurons, start=self.input_size):
                spikes_over_time[i].append(neuron.spike_occurred)
                neuron.spike_occurred = 0

        # Plot the spikes
        self.plot_spikes(spikes_over_time, time_steps)

    def plot_spikes(self, spikes_over_time, time_steps):
        """ Plot spikes for each neuron over time. """
        plt.figure(figsize=(10, 6))

        input_color = 'blue'
        output_color = 'red'

        # Iterate over all neurons (input and output neurons)
        for neuron_idx, spikes in spikes_over_time.items():
            #color = input_color if neuron_idx < self.input_size else output_color
            label = f"Input Neuron {neuron_idx}" if neuron_idx < self.input_size else f"Output Neuron {neuron_idx - self.input_size}"

            plt.plot(range(time_steps), spikes, label=label)

        plt.xlabel('Time Step')
        plt.ylabel('Spike')
        plt.title('Spike Train of Neurons Over Time')
        plt.legend()
        plt.show()


# Network Initialization
snn = SNN(input_size, output_size)

snn.run(T)
