# snn/neuron.py

import config

class Neuron:
    """
    Class representing a single neuron in the SNN.
    """
    def __init__(self, index):
        """
        Class representing a single neuron in the SNN.
        :param index: (int) Index of the neuron within its layer.
        """
        self.index = index

        # list of synapses connected to this neuron
        self.synapses_to_next_layer = []            # outgoing synapses
        self.synapses_to_prev_layer = []            # incoming synapses

        # membrane properties
        self.membrane_potential = 0                 # current membrane potential
        self.bias = 0.1                             # initial bias
        self.membrane_time = config.MEMBRANE_TIME   # membrane time constant (in ms)

    def calc_membrane_potential(self, t, psp):
        """
        Calculate the membrane potential of the neuron at time t using presynaptic inputs.
        :param t: current time (in ms)
        :param psp: dictionary of PSP {neuron_index: [spike_times]}
        """
        self.membrane_potential = self.bias

        for synapse in self.synapses_to_prev_layer:
            # arrival time of the spike at the synapse
            t_new = t - synapse.delay
            if t_new >= 0:
                # check if the presynaptic neuron is in PSP at the new time
                in_psp = self.is_in_PSP(t_new, synapse.input_neuron, psp)
                # accumulate weighted PSPs from all incoming synapses
                self.membrane_potential += synapse.weight * in_psp

    def is_in_PSP(self, t, input_neuron, psp):
        """
        Check if the presynaptic neuron is in PSP at time t.
        :param t: current time (in ms)
        :param input_neuron: Neuron to be checked on its spike history
        :param psp: dictionary of PSP {neuron_index: [spike_times]}
        :return: 1 if neuron is in PSP at time t, 0 otherwise
        """
        if t in psp.get(input_neuron.index, []):
            return 1
        else:
            return 0