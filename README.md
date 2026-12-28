# MNIST Digits Neural Network

A small beginner project that teaches a computer to recognize handwritten digits from 0 to 9. It is written in Python with [PyTorch](https://pytorch.org/), a library for building neural networks.

A **neural network** is a program that learns patterns from examples. This one learns from **MNIST**, a well-known collection of 70,000 labeled, 28×28-pixel grayscale images of handwritten digits.

**Result:** the trained network reads about **97.3%** of the 10,000 test images correctly.

## What you need

- Python 3 (this project was tested with Python 3.15.2, torch 2.16.0 and torchvision 0.29.2)
- An internet connection for the first run, to download the libraries and images

You do not need a graphics card.

## Set up

Type these commands in a terminal. They are for macOS and Linux.

1. Download the project and go into its folder:

   ```bash
   git clone https://github.com/SiddharthMishraPersonal/mnist-digits-neural-network.git
   cd mnist-digits-neural-network
   ```

2. Create a virtual environment (a private space for this project's libraries) and turn it on:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, use `py -m venv .venv` and then `.venv\Scripts\activate`.

3. Install the libraries:

   ```bash
   pip install torch torchvision
   ```

## Run it

Run these commands in order. If you open a new terminal later, turn the virtual environment on again first.

### 1. Train the network

```bash
python train.py
```

The first run downloads the images into a `data/` folder (about 63 MB). The network then goes through the training images five times. Each full pass is called an **epoch**.

Example output:

```text
Epoch 1: Validation Accuracy: 0.9407
Epoch 2: Validation Accuracy: 0.9528
Epoch 3: Validation Accuracy: 0.9593
Epoch 4: Validation Accuracy: 0.9655
Epoch 5: Validation Accuracy: 0.9700
```

An accuracy of `0.9700` means 97% correct. The best version of the network is saved as `mnist_model.pt`, replacing any earlier one.

### 2. Test the network

```bash
python evaluate.py
```

This checks the saved network on 10,000 images it did not learn from, then prints:

- **The test accuracy**, such as `Test accuracy: 97.31%`.
- **A 10×10 table of results.** Each row is the real digit and each column is the network's guess, both counted from 0 to 9. Numbers on the diagonal, from top left to bottom right, are correct guesses.

Your numbers may differ slightly.

### 3. Try your own image

```bash
python predict.py my_digit.png
```

Replace `my_digit.png` with the path to your image. The program prints its best guess and the chance it gives each digit.

For the best results, use a clear picture of **one** digit, written in thick, dark pen on plain, light paper. Expect more mistakes here than in the test above: in a check with 1,000 MNIST test digits converted to dark-on-light pictures, `predict.py` got about 81% right. It can be wrong even when it shows a high percentage.

## How it works

1. **Load:** the 60,000 MNIST training images are split into 54,000 for learning and 6,000 for checking progress (validation). The 10,000 test images are kept for the final test.
2. **Guess:** each image becomes 784 numbers (28 × 28), which pass through the network:

   ```text
   784 pixel values → 128 values → 10 scores, one for each digit
   ```

3. **Learn:** the program measures how wrong each guess is and slightly adjusts the network's 101,770 internal numbers to improve it.
4. **Save:** after each epoch, the network is saved if it did better on the validation images than before.

## Files

| File | What it does |
|---|---|
| `data.py` | Downloads the images and splits them into groups |
| `model.py` | Defines the structure of the network |
| `train.py` | Trains the network and saves the best version |
| `evaluate.py` | Tests the saved network on the test images |
| `predict.py` | Guesses the digit in your own image |
| `AGENTS.md` | Instructions for AI coding assistants working on this project |

The `data/` folder and `mnist_model.pt` are created on your computer and are not stored in Git.

## Common problems

| Problem | Fix |
|---|---|
| `No module named 'torch'` | Turn on the virtual environment, then run `pip install torch torchvision` |
| `No such file or directory: 'mnist_model.pt'` | Run `python train.py` first |
| `IndexError: list index out of range` from `predict.py` | Add the path to your image after `predict.py` |
| `No digit found in the image.` | Use a clearer picture with a darker digit on a plain background |

## License

This project uses the [MIT License](LICENSE).
