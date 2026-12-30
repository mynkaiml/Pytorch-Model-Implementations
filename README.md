# PyTorch model implementations

My first example is a [multilayer perceptron for Fashion-MNIST](Simple%20ANN.ipynb). I wrote the training loop explicitly so I could follow what happens to one batch of images.

I then built a [CNN for CIFAR-10](CNNinPYTORCH.ipynb). I kept the images in their original 32 × 32 shape through the first two convolutions and pooled after each pair of convolutions.

## Run either notebook

```bash
python -m pip install torch torchvision jupyterlab
python -m jupyterlab
```

Open a notebook and run the cells in order. Torchvision downloads the dataset to `data/` on the first run. Both notebooks use CUDA when available and otherwise run on the CPU.

## CIFAR-10 CNN

Each of the three blocks has two convolutions with batch normalization and ReLU, followed by max pooling. The final 128 × 4 × 4 feature maps flatten to 2,048 values. A 256-unit hidden layer with dropout feeds the ten output scores.

| My Colab runs | Epochs | Training accuracy | Test accuracy |
| --- | ---: | ---: | ---: |
| Two convolutions | 10 | 91.60% | 71.15% |
| Six convolutions | 20 | 95.96% | 83.70% |

The deeper model gained 12.55 percentage points on the test set. I also changed the training duration and regularization, so I can't attribute the full gain to depth. The notebook implements the six-layer model and tracks validation loss and accuracy on 5,000 held-out training images each epoch. It evaluates the test set at the end.

## Fashion-MNIST MLP

1. The data loader supplies up to 64 grayscale images. Flattening turns each 28 × 28 image into 784 values.
2. Two hidden layers with 128 and 64 units apply ReLU. The last layer produces ten raw scores per image.
3. Cross-entropy compares those scores with the labels. After backpropagation, AdamW updates the weights.
4. The loop accumulates loss and correct predictions across each epoch.

The MLP's printed accuracy is **training accuracy**. The notebook creates a test loader but doesn't evaluate on it. For a separate experiment with held-out test results, see my [Keras comparison](https://github.com/mynkaiml/fashion-mnist-classifiers).

[Encoder–decoder Transformer in PyTorch](https://github.com/mynkaiml/pytorch-transformer) · [Deep learning project index](https://github.com/mynkaiml/Deep-Learning-Journey)
