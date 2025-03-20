import matplotlib.pyplot as plt
import numpy as np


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
        self.bias = 0
        self.spike_time = -1
        self.membrane_time = 10

    # membrane potential calculation at time t
    def calc_membrane_potential(self, t, psp):
        self.membrane_potential = self.bias

        for synapse in self.synapses_to_prev_layer:
            t_new = t - synapse.delay
            if t_new >= 0:
                in_psp = self.is_in_PSP(t_new, synapse.input_neuron.index, psp)
                self.membrane_potential += synapse.weight * in_psp

    def is_in_PSP(self, t, input_neuron_index, psp):
        if t in psp.get(input_neuron_index, []):
            return 1
        else:
            return 0

            # return if neuron spiked in time window [t, t + membrane_time)
    def spike_occurred_in_time_window(self, t):
        # spike did not occur yet
        if self.spike_time == -1:
            return 0
        return 1 if self.spike_time <= t < self.spike_time + self.membrane_time else 0

    # return if neuron spiked at time t
    def spike_occurred_at_time(self, t):
        # spike did not occur yet
        if self.spike_time == -1:
            return 0
        return 1 if t == self.spike_time else 0


class SNN:
    def __init__(self, snn_layers):
        self.neurons = self._generate_neurons(snn_layers)
        self._generate_synapses()

        # for each neuron, store the spike activity
        #self.spike_activity = {
        #    "input": [[] for _ in self.neurons["input"]],
        #    "output": [[] for _ in self.neurons["output"]]
        #}

        self.spike_times = {
            "input": [[] for _ in self.neurons["input"]],
            "output": [[] for _ in self.neurons["output"]]
        }

        # for each input neuron, store the psp times
        self.post_synaptic_potentials = {
            i: [] for i in range(len(self.neurons["input"]))
        }

    def _generate_neurons(self, snn_layers):
        neurons = {}
        for name, size in snn_layers.items():
            neurons[name] = [Neuron(index) for index in range(size)]
        return neurons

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
                self.spike_times["input"][i].append(t)
                # append t - t + membrane_time to post synaptic potentials
                self.post_synaptic_potentials[i] += list(range(t, t + input_neuron.membrane_time))

    def _select_output_neuron_to_spike(self, t):
        output_neurons = self.neurons["output"]
        membrane_potentials = np.array([neuron.membrane_potential for neuron in output_neurons])

        # TODO: based on answer of prof add or delete the following line
        # no neuron spikes
        # if np.all(membrane_potentials <= 0):
        #     return None, np.zeros(len(output_neurons))

        # multinomial distribution to select output neuron to spike
        exp_potentials = np.exp(membrane_potentials)
        probabilities = exp_potentials / np.sum(exp_potentials)

        # randomly select output neuron to spike based on probabilities
        selected = np.random.choice(len(output_neurons), p=probabilities)
        output_neurons[selected].spike_time = t

        self.spike_times["output"][selected].append(t)

        return selected, probabilities

    def learn_weights(self, t, neuron_index, eta=0.1):
        spiking_output_neuron = self.neurons["output"][neuron_index]

        for synapse in spiking_output_neuron.synapses_to_prev_layer:
            input_neuron = synapse.input_neuron

            input_spike = input_neuron.spike_occurred_in_time_window(t)
            output_spike = spiking_output_neuron.spike_occurred_at_time(t)

            if output_spike == 1 and input_spike == 1:
                synapse.weight += eta * (np.exp(-synapse.weight) - 1)
            elif output_spike == 1 and input_spike == 0:
                synapse.weight -= eta
            else:
                synapse.weight += 0

    def learn_bias(self, neuron_index, eta=0.1):
        spiking_output_neuron = self.neurons["output"][neuron_index]

        spiking_output_neuron.bias += eta * (np.exp(-spiking_output_neuron.bias) - 1)

    def learn_delays(self, t, neuron_index, eta_0=0.1, eta_d=0.1):
        spiking_output_neuron = self.neurons["output"][neuron_index]
        Tm = spiking_output_neuron.membrane_time

    def _plot_spikes(self, time_steps):
        plt.figure(figsize=(12, 6))
        colors = {"input": "blue", "output": "red"}
        neuron_index = 0
        labels = []

        for layer in ["input", "output"]:
            for i, spike_times in enumerate(self.spike_times[layer]):
                for spike_time in spike_times:
                    plt.vlines(spike_time, neuron_index - 0.1, neuron_index + 0.1,
                               color=colors[layer], linewidth=3)
                labels.append(f"{layer.capitalize()} {i + 1}")
                neuron_index += 1

        plt.xlim(0, time_steps)
        plt.xlabel("Time Step")
        plt.ylabel("Neurons")
        plt.title("Spike Activity Over Time")
        plt.yticks(range(len(labels)), labels)
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.grid(axis="y", linestyle="--", alpha=0.7)

        plt.plot([], [], color=colors["input"], linewidth=2, label="Input Spikes")
        plt.plot([], [], color=colors["output"], linewidth=2, label="Output Spikes")
        plt.legend(title="Legend", loc="upper right")

        plt.show()

    def _plot_spikes_and_psp(self, time_steps):
        plt.figure(figsize=(12, 6))
        colors = {"input": "blue", "output": "red", "psp": "green"}
        neuron_index = 0
        labels = []

        # input spikes and psp
        for i, spike_times in enumerate(self.spike_times["input"]):
            # spikes
            for spike_time in spike_times:
                plt.vlines(spike_time, neuron_index - 0.1, neuron_index + 0.1,
                           color=colors["input"], linewidth=3)

            # psp
            for psp_time in self.post_synaptic_potentials.get(i, []):
                plt.hlines(neuron_index, psp_time, psp_time + 1, color=colors["psp"],
                           linestyle="dashed", linewidth=2)

            labels.append(f"Input {i + 1}")
            neuron_index += 1

        # output spikes
        for i, spike_times in enumerate(self.spike_times["output"]):
            for spike_time in spike_times:
                plt.vlines(spike_time, neuron_index - 0.1, neuron_index + 0.1,
                           color=colors["output"], linewidth=3)

            labels.append(f"Output {i + 1}")
            neuron_index += 1

        plt.xlim(0, time_steps)
        plt.xlabel("Time Step")
        plt.ylabel("Neurons")
        plt.title("Spikes and PSP Over Time")
        plt.yticks(range(len(labels)), labels)
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.grid(axis="y", linestyle="--", alpha=0.7)

        # Add legend and show the plot
        plt.plot([], [], color=colors["input"], linewidth=2, label="Input Spikes")
        plt.plot([], [], color=colors["output"], linewidth=2, label="Output Spikes")
        plt.plot([], [], color=colors["psp"], linestyle="dashed", linewidth=2, label="PSP")
        plt.legend(title="Legend", loc="upper right")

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
            biases = [round(neuron.bias, 4) for neuron in neurons]
            print(f"{layer_name.capitalize()} Layer: {dict(enumerate(biases, start=1))}")

        print("\nFinal Synaptic Weights and Delays:")
        print("-" * 20)
        for layer_name, neurons in self.neurons.items():
            for neuron_idx, neuron in enumerate(neurons, start=1):
                weights = dict(enumerate([round(synapse.weight, 4) for synapse in neuron.synapses_to_next_layer], start=1))
                delays = dict(enumerate([round(synapse.delay, 4) for synapse in neuron.synapses_to_next_layer], start=1))

                if weights:
                    print(f"{layer_name.capitalize()} Neuron {neuron_idx}:")
                    print(f"  Weights: {weights}")
                    print(f"  Delays:  {delays}")

        print("=" * 30)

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

        print("output spike activity")
        #print(self.spike_activity["output"][0])
        #print(self.spike_activity["output"][1])

    def run(self, time_steps):
        output_membrane_potentials = {i: [] for i in range(len(self.neurons["output"]))}

        for t in range(time_steps):

            self._spike_fixed(t)
            #for i, neuron in enumerate(self.neurons["input"]):
            #    self.spike_activity["input"][i].append(neuron.spike_occurred_at_time(t))

            for i, neuron in enumerate(self.neurons["output"]):
                neuron.calc_membrane_potential(t, self.post_synaptic_potentials)
                output_membrane_potentials[i].append(neuron.membrane_potential)

            spiking_output_neuron_idx, probabilities = self._select_output_neuron_to_spike(t)

            #for i, neuron in enumerate(self.neurons["output"]):
            #    self.spike_activity["output"][i].append(neuron.spike_occurred_at_time(t))

            #self.learn_weights(t, spiking_output_neuron_idx)
            #self.learn_bias(spiking_output_neuron_idx)
            #self.learn_delays(t, spiking_output_neuron_idx)


            if t == t_star:
                self._print_results_at_time(t, output_membrane_potentials, spiking_output_neuron_idx, probabilities)


        #self._plot_spikes(time_steps)
        self._plot_spikes_and_psp(time_steps)
        self._plot_output_membrane_potentials(output_membrane_potentials, time_steps)
        self._print_results()
        self._print_spikes_and_psp()


if __name__ == "__main__":
    layers = {"input": 3, "output": 2}
    snn = SNN(layers)

    t_star = 60
    T = 80
    snn.run(T)