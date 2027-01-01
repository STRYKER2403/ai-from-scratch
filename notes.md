# ai-from-scratch

Chapter 1: Neural Networks

Neural networks solve fuzzy tasks (like recognizing a badly pixelated handwritten digit) by breaking them into smaller patterns across layers.

Each neuron computes a weighted sum from the previous layer's inputs, shifts it with a bias, and passes it through an activation function:

`new_activation = activation_fn(sum(weight * input_activation) + bias)`

- Activation: How brightly the neuron lights up (higher number = brighter).
- Weight: How much each input counts or matters.
- Bias: The baseline bar/starting point (how easy or hard it is to light up).
- Sigmoid: Squishes the sum between `0` and `1` (older approach). Modern networks mostly use ReLU (Rectified Linear Unit, `max(0, x)`) or smoother variants like GELU / SwiGLU in LLMs.

Chapter 2: Gradient Descent

- Cost (Loss) Function: Measures how badly the neural network is performing on a task (higher = worse, `0` = perfect).

- Gradient: Tells you the direction to nudge each weight/bias to lower the cost, and how sensitive each one is (bigger magnitude = nudge it more).

- Gradient Descent: Repeatedly stepping downhill (subtracting a small step along the gradient) to minimize the cost function. Note: it can settle in a local minimum, not always the global lowest point.

- Train vs. Test Data: You must evaluate on unseen data—scoring high only on training data just means the model memorized it (overfitting).

Chapter 3: Backpropagation

- Backpropagation: The algorithm that works backward from the output layer to the first layer to calculate the gradient—how much each weight and bias contributed to the cost/error. (Gradient descent then actually applies those nudges.)

- 3 levers at each layer: To change an output, a neuron can adjust its weights, adjust its bias, or pass the nudge backward to change the previous layer's activations.

- Mini-batches & SGD: Computing the exact gradient across the entire dataset is way too slow. Splitting the training data into small random mini-batches gives Stochastic Gradient Descent (SGD)—much faster per step, just noisier (a zig-zag path downhill instead of a straight line).

Chapter 4: Transformers (LLMs)

- Tokens & Embeddings: Input text is split into tokens (words/sub-words) and converted into embeddings (vectors of numbers capturing meaning + position, where similar relationships point in similar directions).

- Transformer flow: Processes all tokens together in parallel, alternating between Attention blocks (tokens share context with each other) and MLP blocks (each token individually processes patterns using Ch. 1-style neural nets).

- Unembedding + Softmax: Outputs a raw score for every possible next token, then Softmax converts the whole list into probabilities (`0` to `1`) that sum to `1.0` (100%).

- Temperature: Controls how random the next-token pick is (`0` = safest/most likely, higher = more creative/unpredictable).

- Link to Ch. 1–3: A Transformer is literally a huge neural network (Ch. 1) trained to minimize next-token prediction error (Ch. 2) using backpropagation (Ch. 3).

Chapter 5: Attention in Transformers

- Attention: Lets tokens exchange context so each embedding represents meaning in context, not just in isolation.

- Query / Key / Value (Search analogy):
  - Query (`Q`): The question a token asks (what it's looking for).
  - Key (`K`): The label/tag on every token (used with `Q` to compute relevance scores).
  - Value (`V`): The actual information pulled from relevant tokens and added to the current token's embedding.

- Multi-Head Attention: Runs many attention heads in parallel so the model learns different types of relationships at once. Stacked with MLP (Multi layer perceptron) (nothing but neural network) blocks, this forms a Transformer.

- Causal Masking: Decoder LLMs (like GPT) hide future tokens so the model can't cheat while learning to predict the next token. (Encoder models like BERT skip the mask and read both directions.)
