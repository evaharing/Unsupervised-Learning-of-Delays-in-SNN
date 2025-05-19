# snn/neuron.py

import config

class Neuron:
    def __init__(self, index):
        self.index = index
        self.synapses_to_next_layer = []
        self.synapses_to_prev_layer = []

        self.membrane_potential = 0
        self.bias = 0.1
        self.membrane_time = config.MEMBRANE_TIME

    # membrane potential calculation at time t
    def calc_membrane_potential(self, t, psp):
        self.membrane_potential = self.bias

        for synapse in self.synapses_to_prev_layer:
            t_new = t - synapse.delay
            if t_new >= 0:
                in_psp = self.is_in_PSP(t_new, synapse.input_neuron, psp)
                self.membrane_potential += synapse.weight * in_psp

    def is_in_PSP(self, t, input_neuron, psp):
        if t in psp.get(input_neuron.index, []):
            return 1
        else:
            return 0