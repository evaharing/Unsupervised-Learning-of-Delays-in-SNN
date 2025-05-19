# snn/synapse.py

class Synapse:
    def __init__(self, input_neuron, output_neuron, weight, delay):
        """
        Synapse class representing a connection between two neurons.
        :param input_neuron: presynaptic neuron
        :param output_neuron: postsynaptic neuron
        :param weight: synaptic weight, representing the strength of the connection
        :param delay: synaptic delay, representing the time it takes for a spike to travel from the presynaptic neuron to the postsynaptic neuron
        """
        self.input_neuron = input_neuron
        self.output_neuron = output_neuron
        self.weight = weight
        self.delay = delay