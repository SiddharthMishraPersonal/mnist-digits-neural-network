# What: loads Python's system tools.
# Why: this script reads command-line arguments and can stop with a message.
# When: once, when predict.py starts.
import sys

# What: loads PyTorch, a library for building and running neural networks.
# Why: it handles image tensors and model calculations.
# When: once, when predict.py starts.
import torch

# What: loads Pillow, a Python image library.
# Why: it opens, rotates, converts, and adjusts the handwritten-image file.
# When: once, when predict.py starts.
from PIL import Image, ImageOps

# What: loads torchvision image conversion tools.
# Why: it converts the image to a PyTorch grid of numbers and resizes it.
# When: once, when predict.py starts.
from torchvision import transforms

# What: imports this project's network-building function.
# Why: the prediction network must have the same structure used during training.
# When: once, when predict.py starts.
from model import build_model


def prepare(path):
    """
    Receives: path (the file location of the handwritten-digit image).
    What: opens and cleans the image, centers the digit, and returns a 28-by-28 PyTorch image grid.
    Returns: a tensor shaped like one MNIST training image.
    Why: the saved neural network expects MNIST-style image formatting.
    When: runs once for the image path when the program predicts a digit.
    """

    # What: fixes image orientation and converts the photo to grayscale (single brightness values).
    # Why: the network expects one brightness channel, not red, green, and blue channels.
    # When: once, at the start of prepare().
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")

    # What: stretches the darkest and brightest pixel values apart.
    # Why: this makes the digit easier to separate from the background.
    # When: immediately after the image is opened.
    img = ImageOps.autocontrast(img)

    # What: converts the image to a grid of values from 0 to 1 and removes the extra channel dimension.
    # Why: PyTorch models calculate using numerical tensors.
    # When: immediately after autocontrast.
    pixels = transforms.ToTensor()(img)[0]

    # What: checks whether the image mostly contains light pixels.
    # Why: a digit may have been photographed on light or dark background.
    # When: after the pixel grid is created; the indented block runs only for a light background.
    if pixels.median() > 0.5:

        # What: flips light pixels to dark and dark pixels to light.
        # Why: this makes the digit resemble white-on-black MNIST images.
        # When: only inside the light-background check.
        pixels = 1 - pixels

    # What: changes weak, low-brightness pixels to zero.
    # Why: removes faint background texture that could confuse the model.
    # When: after the background-color adjustment.
    pixels[pixels < 0.4] = 0

    # What: finds the row and column positions of every nonzero pixel.
    # Why: these positions mark the area containing the digit.
    # When: after the pixels are cleaned.
    rows, cols = torch.nonzero(pixels, as_tuple=True)

    # What: checks whether no visible pixels remain.
    # Why: the script cannot crop or predict an empty image.
    # When: after nonzero pixel positions are found; the block below runs only if the image is empty.
    if len(rows) == 0:

        # What: prints an error and stops the program.
        # Why: prevents confusing later errors when no digit exists.
        # When: only when no nonzero pixels remain.
        sys.exit("No digit found in the image.")

    # What: crops the grid to the smallest rectangle around visible digit pixels.
    # Why: unused border space should not affect positioning.
    # When: after confirming that a digit exists.
    digit = pixels[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    # What: stores the cropped digit's height and width.
    # Why: we need these values to resize the digit.
    # When: after cropping, before scaling.
    h, w = digit.shape

    # What: calculates a scaling factor that fits the larger side into 20 pixels.
    # Why: MNIST digits normally fit inside a small 20-pixel region.
    # When: immediately after reading the digit size.
    scale = 20 / max(h, w)

    # What: converts the scaled height and width into whole numbers.
    # Why: an image grid uses integer row and column sizes.
    # When: immediately after calculating scale.
    h, w = max(1, round(h * scale)), max(1, round(w * scale))

    # What: resizes the cropped digit to the calculated size.
    # Why: it is prepared for placement on a 28-by-28 canvas.
    # When: after the target size is calculated.
    digit = transforms.functional.resize(digit[None], [h, w], antialias=True)[0]

    # What: creates a 28-by-28 grid with one image channel and no initial brightness.
    # Why: MNIST images have this exact shape and black background.
    # When: once, after resizing the digit.
    canvas = torch.zeros(1, 1, 28, 28)

    # What: finds the average row of the ink, counting brighter pixels more.
    # Why: this is the digit's up-and-down balance point.
    # When: immediately after creating the canvas.
    row_center = (digit.sum(dim=1) * torch.arange(h)).sum() / digit.sum()

    # What: finds the average column of the ink in the same way.
    # Why: this is the digit's left-and-right balance point.
    # When: immediately after finding row_center.
    col_center = (digit.sum(dim=0) * torch.arange(w)).sum() / digit.sum()

    # What: picks the top row that puts the balance point at row 14.
    # Why: MNIST centers ink this way; min and max keep the digit on the canvas.
    # When: after both balance points are found.
    top = min(max(round(14 - row_center.item()), 0), 28 - h)

    # What: picks the left column that puts the balance point at column 14.
    # Why: centers the ink sideways without going off the canvas.
    # When: immediately after finding top.
    left = min(max(round(14 - col_center.item()), 0), 28 - w)

    # What: places the resized digit in the canvas center and normalizes its brightest pixel to 1.
    # Why: this matches the brightness range used by MNIST.
    # When: after the center offsets are calculated.
    canvas[0, 0, top:top + h, left:left + w] = digit / digit.max()

    # What: sends the prepared 28-by-28 image back to the caller.
    # Why: the model can then predict from it.
    # When: at the end of prepare().
    return canvas


# What: checks whether predict.py was started directly.
# Why: prediction code should not run automatically when another file imports it.
# When: just before the prediction block.
if __name__ == "__main__":

    # What: creates the same neural-network structure used during training.
    # Why: saved weights must match the structure.
    # When: once, when predict.py is run directly.
    model = build_model()

    # What: loads the saved learned weights into the network.
    # Why: prediction uses past training instead of repeating it.
    # When: once, immediately after creating the network.
    model.load_state_dict(torch.load("mnist_model.pt", weights_only=True))

    # What: switches the network to evaluation mode.
    # Why: prediction should not update any learned weights.
    # When: once, after the saved weights are loaded.
    model.eval()

    # What: turns off gradient recording for the indented block.
    # Why: prediction needs no learning and uses less memory.
    # When: while the model prepares probabilities.
    with torch.no_grad():

        # What: prepares the image, gets 10 scores, and converts them to probabilities.
        # Why: probabilities show how confident the model is about each digit.
        # When: once, while no-gradient prediction is active.
        chances = torch.softmax(model(prepare(sys.argv[1])), dim=1)[0]

    # What: prints the digit with the highest probability.
    # Why: it gives the model's main answer.
    # When: after the probability calculation finishes.
    print(f"This looks like a {chances.argmax().item()}")

    # What: takes each digit and its probability in turn.
    # Why: every digit's confidence should be shown.
    # When: after the main answer, once for digits 0 through 9.
    for digit, chance in enumerate(chances):

        # What: prints a digit and its probability as a percentage with one decimal place.
        # Why: lets the user compare confidence across all digits.
        # When: once for each digit inside the loop.
        print(f"  {digit}: {chance.item():.1%}")
