# created by Eva Haring

import random

from numpy import *

T = 100                 # spike train
Tm = 10                 # Membrane time

class Neuron:
    # members
    index_i = 0
    index_j = 0
    value = 0

    next_neuron = 0             # linked list next
    previous_neuron = 0         # linked list prev

    layer = 0                   # x position of neuron in nn
    i = 0                       # y position of neuron in nn

    spike_time = 0
    delay_of_spike = 0

    def __init__(self, index_i, index_j):
        self.index_i = index_i
        self.index_j = index_j
        self.value = index_j

        # TODO remove later: use same seed for weight generation
        random.seed(1)

    # init weights
    cols = 4
    rows = 4
    weights =  2 * random.random((rows, cols)) - 1


class NN:
    num_input_neurons = 0
    num_hidden_layers = 0
    num_hidden_neurons_per_layer = 0
    num_output_neurons = 0
    num_layers = 0
    num_neurons = 0
    nn = [[]]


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

        self.generateArchitecture()
        # TODO generate weights
        self.generateWeights()


    def generateArchitecture(self):
        if num_hidden_layers == 0:
            max_neurons_per_layer = max(num_input_neurons, num_output_neurons)
        else:
            max_neurons_per_layer = max(num_input_neurons, num_hidden_neurons_per_layer, num_output_neurons)

        # init nn size
        self.nn = [["EMPTY" for _ in range(self.num_layers)] for _ in range(max_neurons_per_layer + 1)]

        # init labels
        self.nn[0][0] =                 " -------INPUT LAYER---------"
        for i in range(num_hidden_layers):
             self.nn[0][i+1] =          f"------HIDDEN LAYER {i+1} ------"
        self.nn[0][self.num_layers - 1] =    "-------OUTPUT LAYER-------- "

        # fill nn with neurons
        for i in range(1, self.num_input_neurons + 1):
            self.nn[i][0] = f"neuron {i - 1} in layer 0"

        for i in range(1, self.num_hidden_neurons_per_layer + 1):
            for j in range(1, self.num_hidden_layers + 1):
                self.nn[i][j] = f"neuron {i - 1} in layer {j}"

        for i in range(1, self.num_output_neurons + 1):
            self.nn[i][self.num_layers - 1] = f"neuron {i - 1} in layer {self.num_layers - 1}"


    def printArchitecture(self):
        print("---------------------------------------------------------------------------------------")
        print(f"num input neurons   : {num_input_neurons}")
        print(f"num hidden layers   : {num_hidden_layers}")
        print(f"neurons per h layer : {num_hidden_neurons_per_layer}")
        print(f"num output neurons  : {num_output_neurons}")
        print(f"num layers          : {self.num_layers}")

        print("-------------------------------------NN Architecture-----------------------------------")

        for row in self.nn:
            print("|" + " | ".join(f"{cell:^29}" for cell in row) + "|")

        print("---------------------------------------------------------------------------------------")

    def generateWeights(self):
        pass

    def printWeights(self):
        pass


    # TODO train NN
    # def train(self):



if __name__ == '__main__':
    # num_input_neurons = int(input("Enter number of input neurons: "))
    # num_hidden_layers = int(input("Enter number of hidden layers: "))
    # num_hidden_neurons_per_layer = int(input("Enter number of neurons per hidden layer: "))
    # num_output_neurons = int(input("Enter number of output neurons: "))


    num_input_neurons = 5
    num_hidden_layers = 2
    num_hidden_neurons_per_layer = 3
    num_output_neurons = 3


    nn = NN(num_input_neurons, num_hidden_layers, num_hidden_neurons_per_layer, num_output_neurons)

    nn.printArchitecture()
    nn.printWeights()





    # print(f'weights before training {neuron.weights}')
#
    # # create input
    # t_star = []
    # for i in range(num_inputs):
    #     t_star.append(random.uniform(low=0, high=T))
#
    # print(f'training input {t_star}')
#
    # # create true outputs
    # train_outputs = [[]]
#
    # iterations = 10000
    # neuron.train(t_star, train_outputs, iterations)










