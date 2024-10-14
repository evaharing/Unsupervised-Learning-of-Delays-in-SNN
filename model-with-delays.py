# created by Eva Haring


import random

from numpy import *
from streamlit import number_input

T = 100                 # spike train
Tm = 10                 # Membrane time
num_inputs = 4

class Neuron:
    index_i = 0
    index_j = 0
    value = 0

    def __init__(self, index_i, index_j):
        self.index_i = index_i
        self.index_j = index_j
        self.value = index_j

        # TODO remove later: use same seed for weight generation
        random.seed(1)

    # members
    next_neuron = 0
    previous_neuron = 0
    layer = 0                   # x position of neuron in nn
    i = 0                       # y position of neuron in nn

    # init weights
    cols = 4
    rows = 4
    weights =  2 * random.random((rows, cols)) - 1

    def train(self, inputs, outputs, iterations):
        print("TODO")

class NN:
    num_input_neurons = 0
    num_hidden_layers = 0
    num_hidden_neurons_per_layer = 0
    num_output_neurons = 0
    num_layers = 0
    num_neurons = 0
    neurons = [[]]


    weights = [[]]
    membrane_pot_u_k = []    # membrane potential
    delays = []             # delay of the synaptic connection from input i to neuron k

    def __init__(self, num_input_neurons, num_hidden_layers, num_hidden_neurons_per_layer, num_output_neurons):
        self.num_input_neurons = num_input_neurons
        self.num_hidden_layers = num_hidden_layers
        self.num_hidden_neurons_per_layer = num_hidden_neurons_per_layer
        self.num_output_neurons = num_output_neurons
        self.num_layers = 1 + num_hidden_layers + 1
        self.num_neurons = num_input_neurons + num_hidden_layers * num_hidden_neurons_per_layer + num_output_neurons

        # generate neurons
        # generate input neurons
        input = []
        for j in range(num_input_neurons):
            self.neurons.append(Neuron(0, j))
            input.append("input layer  0, neuron: " + f"{j}")
            print(input[j])
            # print(f"input layer  0, neuron: {j}")


        # generate all hidden neurons
        hidden = []
        for i in range(num_hidden_layers):
            # generate 1 hidden layer
            for j in range(num_hidden_neurons_per_layer):
                self.neurons.append(Neuron(i + 1, j))
                # print(f"hidden layer {i+1}, neuron: {j}")

        # generate output neurons
        output = []
        for j in range(num_output_neurons):
            self.neurons.append(Neuron(num_layers - 1, j))
            output.append("output layer " + f"{num_layers - 1}" + ", neuron: " + f"{j}")
            print(output[j])
            # print(f"output layer {num_layers -1}, neuron: {j}")

        print("\n")
        print("----------------------NN Architecture----------------------")
        print("--------INPUT LAYER-------- | --------OUTPUT LAYER---------")
        print("-----------------------------------------------------------")

        max_neurons_per_layer = min(num_input_neurons, num_hidden_neurons_per_layer, num_output_neurons)

        for i in range(max_neurons_per_layer):
            print(f"{input[i]}  " + " | " + f"{output[i]}")


        # TODO generate weights






if __name__ == '__main__':
    num_input_neurons = 2
    num_hidden_layers = 1
    num_hidden_neurons_per_layer = 1
    num_output_neurons = 1

    num_layers = 1 + num_hidden_layers + 1

    nn = NN(num_input_neurons, num_hidden_layers, num_hidden_neurons_per_layer, num_output_neurons)











