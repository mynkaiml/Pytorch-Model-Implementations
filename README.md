# PyTorch model implementations

My first example is a [multilayer perceptron for Fashion-MNIST](Simple%20ANN.ipynb). I wrote the training loop explicitly so I could follow what happens to one batch of images.

## Run the notebook

```bash
python -m pip install torch torchvision jupyterlab
python -m jupyterlab
```

Open **Simple ANN.ipynb** and run the cells in order. Torchvision downloads the dataset to `data/FashionMNIST/` on the first run. The notebook uses CUDA when available and otherwise runs on the CPU.

## Follow one batch

1. The data loader supplies up to 64 grayscale images. Flattening turns each 28 × 28 image into 784 values.
2. Two hidden layers with 128 and 64 units apply ReLU. The last layer produces ten raw scores per image.
3. Cross-entropy compares those scores with the labels. After backpropagation, AdamW updates the weights.
4. The loop accumulates loss and correct predictions across each epoch.

The printed accuracy is **training accuracy**. The notebook creates a test loader but doesn't evaluate on it. For a separate experiment with held-out test results, see my [Keras comparison](https://github.com/mynkaiml/fashion-mnist-classifiers).

[Encoder–decoder Transformer in PyTorch](https://github.com/mynkaiml/pytorch-transformer) · [Deep learning project index](https://github.com/mynkaiml/Deep-Learning-Journey)
