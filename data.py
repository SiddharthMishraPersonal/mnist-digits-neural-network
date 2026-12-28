# What: loads PyTorch, a library for building neural networks.
# Why: we need its random-number tool.
# When: once, when this file is first used.
import torch

# What: loads two data tools.
# Why: DataLoader serves images in batches (small groups); random_split divides a dataset.
# When: once, when this file is first used.
from torch.utils.data import DataLoader, random_split

# What: loads tools from torchvision, PyTorch's image library.
# Why: they provide the MNIST digit images and convert them to numbers.
# When: once, when this file is first used.
from torchvision import datasets, transforms


def load_data():
    """
    Receives: nothing.
    What: gets the MNIST digit images and splits them into training, validation, and test groups.
    Returns: a training loader, a validation loader, a test loader, and the full 60,000-image training dataset.
    Why: the model must learn from some images and be checked on different ones.
    When: runs each time another file calls load_data().
    """

    # What: makes an image-to-tensor converter (a tensor is a grid of numbers).
    # Why: the model only understands numbers.
    # When: made here, used each time an image is read.
    to_tensor = transforms.ToTensor()

    # What: gets 60,000 labeled training images.
    # Why: the model learns from them.
    # When: each load_data call; downloads only if the files are missing.
    full = datasets.MNIST(root='data', train=True, download=True, transform=to_tensor)

    # What: gets 10,000 labeled test images.
    # Why: they allow a final check on unseen images.
    # When: each load_data call; downloads only if the files are missing.
    test = datasets.MNIST(root='data', train=False, download=True, transform=to_tensor)

    # What: makes a random-number tool with fixed start number 42.
    # Why: the split is the same every time.
    # When: just before the split.
    seed = torch.Generator().manual_seed(42)

    # What: splits 60,000 images into 54,000 for training and 6,000 for validation (checking progress).
    # Why: checks need images not used for learning.
    # When: after the images are loaded.
    train, val = random_split(full, [54000, 6000], generator=seed)

    # What: returns training images, 64 at a time, in mixed order.
    # Why: small mixed groups help learning.
    # When: last step of load_data.
    return (DataLoader(train, batch_size=64, shuffle=True),

            # What: also returns validation images, 1,000 at a time.
            # Why: checking needs no mixing, and big groups are quick.
            # When: same return step.
            DataLoader(val, batch_size=1000),

            # What: also returns test images, 1,000 at a time.
            # Why: they are for the final check.
            # When: same return step.
            DataLoader(test, batch_size=1000),

            # What: also returns the full training dataset.
            # Why: other code may need it.
            # When: same return step.
            full)
