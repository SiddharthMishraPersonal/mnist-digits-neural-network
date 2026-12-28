# What: loads nn, PyTorch's neural-network toolbox.
# Why: we need its ready-made layers (steps that transform numbers).
# When: once, when this file is first used.
from torch import nn


def build_model():
    """
    Receives: nothing.
    What: builds a small neural network that recognizes handwritten digits.
    Returns: the new network, which has not learned anything yet.
    Why: lets train.py, evaluate.py, and predict.py build the same network without repeating code.
    When: runs each time another file calls build_model().
    """

    # What: starts a chain of layers.
    # Why: each layer's output must feed the next layer.
    # When: each time build_model runs.
    model = nn.Sequential(

        # What: turns a 28-by-28 image into one list of 784 numbers.
        # Why: the next layer needs a list.
        # When: created now, used each time the model gets images.
        nn.Flatten(),

        # What: turns 784 numbers into 128 using adjustable weights.
        # Why: this layer learns patterns.
        # When: created now, used after Flatten.
        nn.Linear(784, 128),

        # What: changes negative numbers to zero.
        # Why: helps the model learn more than straight-line patterns.
        # When: created now, used after the first Linear.
        nn.ReLU(),

        # What: turns 128 numbers into 10 scores.
        # Why: there is one score per digit, 0 to 9.
        # When: created now, used after ReLU.
        nn.Linear(128, 10),

        # What: turns scores into logarithms of probabilities.
        # Why: makes the 10 digit scores comparable as chances.
        # When: created now, used last.
        nn.LogSoftmax(dim=1)
    )

    # What: sends the network back.
    # Why: so the calling code can use it.
    # When: last step of build_model.
    return model
