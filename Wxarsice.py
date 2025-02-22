import numpy as np

def tanh_activation(x):
    return np.tanh(x)

np.random.seed(42) 

input_size = 3 
hidden_size = 2
output_size = 1

weights_input_hidden = np.random.uniform(-0.5, 0.5, (input_size, hidden_size))
weights_hidden_output = np.random.uniform(-0.5, 0.5, (hidden_size, output_size))

b1 = 0.5
b2 = 0.7

inputs = np.random.uniform(-1, 1, (1, input_size))

hidden_input = np.dot(inputs, weights_input_hidden) + b1
hidden_output = tanh_activation(hidden_input)

output_input = np.dot(hidden_output, weights_hidden_output) + b2
output = tanh_activation(output_input)

print("Inputs:\n", inputs)
print("\nHidden Layer Output:\n", hidden_output)
print("\nFinal Output:\n", output)
