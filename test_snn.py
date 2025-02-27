from snn_with_delays import *


def test_neuron_spiked():
    neuron = Neuron(threshold=1.0, reset_value=0.0)
    neuron.membrane_potential = 1.5
    neuron.process_spike_event(0, 0.1, 0.1, 0.1)

    assert neuron.spike_occurred == 1, "Neuron should have spiked but did not!"

def test_neuron_not_spiked():
    neuron = Neuron(threshold=1.0, reset_value=0.0)
    neuron.membrane_potential = 0.5
    neuron.process_spike_event(0, 0.1, 0.1, 0.1)

    assert neuron.spike_occurred == 0, "Neuron should not have spiked but did!"

def test_weight_update_pre():
    input_neuron = Neuron(threshold=1.0, reset_value=0.0)
    output_neuron = Neuron(threshold=1.0, reset_value=0.0)
    synapse = Synapse(weight=0.5, input_neuron=input_neuron, output_neuron=output_neuron)
    input_neuron.spike_occurred = 1
    synapse.update_weight(0.1)

    assert synapse.weight == 0.5, "Weight should not have changed as only input fired!"

def test_weight_update_post():
    input_neuron = Neuron(threshold=1.0, reset_value=0.0)
    output_neuron = Neuron(threshold=1.0, reset_value=0.0)
    synapse = Synapse(weight=0.5, input_neuron=input_neuron, output_neuron=output_neuron)
    output_neuron.spike_occurred = 1
    synapse.update_weight(0.1)

    assert synapse.weight == 0.4, "Weight should have decrease as only output fired!"

def test_weight_update_both():
    input_neuron = Neuron(threshold=1.0, reset_value=0.0)
    output_neuron = Neuron(threshold=1.0, reset_value=0.0)
    synapse = Synapse(weight=0.5, input_neuron=input_neuron, output_neuron=output_neuron)
    input_neuron.spike_occurred = 1
    output_neuron.spike_occurred = 1
    synapse.update_weight(0.1)

    assert synapse.weight == 0.5 + 0.1 * (np.exp(-0.5) - 1), "Weight should have increased as both neurons fired!"


def test_without_inputs():
    snn = SNN(fill_simulation_parameters(input_size=0, hidden_amount=1, hidden_size=2, output_size=1))

    snn.run(100)
    output_spikes = [neuron.spike_occurred for neuron in snn.layers["output"].neurons]
    assert not any(output_spikes), "Output neurons should NOT spike!"

