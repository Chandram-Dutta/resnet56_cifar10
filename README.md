# ResNet-56 for CIFAR-10

[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) introduced residual connections that allow gradients to flow through shortcut paths, enabling the training of substantially deeper networks. The paper demonstrated that a 56-layer ResNet outperforms shallower networks on CIFAR-10 without suffering from degradation.

This repository contains my implementation of the ResNet architecture for CIFAR-10 following the original paper's design: an initial 3×3 convolution, followed by three groups of residual blocks with filter sizes {16, 32, 64} and downsampling via stride-2 convolutions, ending with global average pooling and a fully connected layer. The depth is controlled by a single parameter `n` (currently set to 9 for ResNet-56). The implementation is done using Python and PyTorch. It uses [uv](https://docs.astral.sh/uv/) as its package manager.

Run `uv sync` to install the dependencies and `uv run main.py` to train and evaluate the model on the CIFAR-10 dataset. The code is formatted in [notebooks as scripts](https://jupytext.readthedocs.io/en/latest/formats-scripts.html) format which helps me to run and evaluate the code better in [Zed REPL](https://zed.dev/docs/repl#python).

Here are the loss and accuracy curves for the training and validation sets over epochs:
![Loss and Accuracy Curves](loss_acc.png)

Here is the learning rate schedule used during training:
![Learning Rate Schedule](lr.png)
