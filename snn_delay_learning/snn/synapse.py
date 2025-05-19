# snn/synapse.py

class Synapse:
    def __init__(self, input_neuron, output_neuron, weight, delay):
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron
        self.weight = weight
        self.delay = delay