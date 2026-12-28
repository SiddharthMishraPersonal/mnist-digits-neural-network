import torch  # What: loads PyTorch, a library for building neural networks. Why: we need it to train and save the model. When: once, when this file starts.
from torch import nn, optim  # What: loads two PyTorch toolboxes. Why: nn measures mistakes; optim improves the model. When: once, when this file starts.
from data import load_data  # What: loads our function from data.py. Why: it prepares the images. When: once, when this file starts.
from model import build_model  # What: loads our function from model.py. Why: it builds the network. When: once, when this file starts.


def accuracy(model, loader):
    """
    Receives: model (the network to check) and loader (batches, or small groups, of images and labels).
    What: counts how many digits the model guesses correctly.
    Returns: a decimal from 0 to 1, such as 0.95 for 95% correct.
    Why: shows how well the model is learning.
    When: runs each time accuracy(...) is called, which is after each training pass.
    """
    model.eval()  # What: switches the model to checking mode. Why: some layer types act differently while learning. When: at the start of each check.
    correct = total = 0  # What: sets both counters to zero. Why: each check needs a fresh count. When: before counting starts.
    with torch.no_grad():  # What: turns off learning records for the indented block. Why: checking needs no learning, so this saves memory. When: while the block below runs.
        for images, labels in loader:  # What: takes one batch at a time. Why: every batch must be checked. When: the block below repeats once per batch.
            guesses = model(images).argmax(dim=1)  # What: picks the highest-scoring digit for each image. Why: that is the model's guess. When: once per batch.
            correct += (guesses == labels).sum().item()  # What: adds the number of right guesses. Why: we need the total correct. When: once per batch, after guessing.
            total += len(labels)  # What: adds the number of images in this batch. Why: we need the total checked. When: once per batch.
    return correct / total  # What: divides right guesses by all guesses and sends back the result. Why: this is the accuracy. When: after all batches are checked.


if __name__ == "__main__":  # What: checks if this file was started directly. Why: stops training from starting when another file imports this one. When: the block below runs only for "python train.py".
    torch.manual_seed(42)  # What: fixes the starting point for random numbers. Why: makes results easier to repeat. When: once, before anything random below.
    train_loader, val_loader, test_loader, _ = load_data()  # What: gets the three image loaders; _ holds a value we do not use. Why: training and checking need images. When: once, before training.
    model = build_model()  # What: builds a new network. Why: we need a model to train. When: once, before training.
    loss_fn = nn.CrossEntropyLoss()  # What: makes a tool that measures how wrong guesses are (the loss). Why: the model learns by lowering this number. When: made once, used for every training batch.
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # What: makes Adam, a tool that adjusts the model's weights (its adjustable numbers). Why: lr=0.001 keeps the changes small. When: made once, used for every training batch.

    best = 0  # What: sets the best accuracy so far to zero. Why: gives the first result something to beat. When: once, before training.
    for epoch in range(1, 6):  # What: counts from 1 to 5. Why: the model learns more by seeing the images several times. When: the block below runs once per epoch (one full pass through the training images).
        model.train()  # What: switches the model to learning mode. Why: accuracy() switched it to checking mode. When: at the start of each epoch.
        for images, labels in train_loader:  # What: takes one batch of training images and answers. Why: the model learns in small steps. When: the block below repeats once per batch.
            scores = model(images)  # What: gets the model's 10 digit scores for each image. Why: we need guesses to compare with the answers. When: once per batch.
            loss = loss_fn(scores, labels)  # What: measures how wrong the scores are. Why: tells us how much to improve. When: once per batch, after scoring.
            optimizer.zero_grad()  # What: clears the previous batch's gradients (directions for changing weights). Why: otherwise they would add up. When: once per batch, before new ones are calculated.
            loss.backward()  # What: calculates new gradients. Why: shows how each weight affected the mistake. When: once per batch, after clearing.
            optimizer.step()  # What: changes the weights slightly. Why: this is the step where the model improves. When: once per batch, after backward.

        val_acc = accuracy(model, val_loader)  # What: checks accuracy on the validation images. Why: the model did not learn from these, so the check is fair. When: at the end of each epoch.
        print(f"Epoch {epoch}: Validation Accuracy: {val_acc:.4f}")  # What: shows the epoch number and accuracy with 4 decimal places. Why: lets you watch progress. When: after each check.
        if val_acc > best:  # What: compares the new accuracy with the best so far. Why: we only want to keep the best model. When: the block below runs only if the new result is higher.
            best = val_acc  # What: stores the new best accuracy. Why: later epochs must beat it. When: only after an improvement.
            torch.save(model.state_dict(), "mnist_model.pt")  # What: saves the learned weights to a file, replacing any older one. Why: we can use them later without retraining. When: only after an improvement.
