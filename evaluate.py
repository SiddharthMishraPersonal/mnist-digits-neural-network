import torch  # What: loads PyTorch, a library for building and running neural networks. Why: the evaluator needs tensors and saved-model tools. When: once, when evaluate.py starts.
from data import load_data  # What: imports the project's function that prepares MNIST images. Why: we need the test-image loader. When: once, when evaluate.py starts.
from model import build_model  # What: imports the project's function that creates the network structure. Why: the saved weights must load into the matching structure. When: once, when evaluate.py starts.

_, _, test_loader, _ = load_data()  # What: requests all four prepared values but keeps only test_loader. Why: load_data() returns training, validation, test, and full datasets. When: once, before loading the model.
model = build_model()  # What: creates the same network structure used during training. Why: PyTorch cannot restore weights without the matching structure. When: once, after test data is prepared.
model.load_state_dict(torch.load("mnist_model.pt", weights_only=True))  # What: loads saved learned weights from mnist_model.pt into the network. Why: this reuses trained results instead of retraining. When: once, after the network structure is created.
model.eval()  # What: switches the network to checking mode. Why: testing should not change or learn from the test images. When: once, before the test loop starts.

table = torch.zeros(10, 10, dtype=torch.int64)  # What: creates a 10-by-10 table of whole-number counters. Why: each row and column counts an actual digit and a predicted digit. When: once, before testing starts.
with torch.no_grad():  # What: turns off gradient recording for the indented block. Why: testing needs no learning calculations and uses less memory. When: while the test loops run.
    for images, labels in test_loader:  # What: takes one batch of test images and their actual labels. Why: the test dataset is checked in small, manageable groups. When: once per batch.
        for actual, guess in zip(labels, model(images).argmax(dim=1)):  # What: pairs each actual label with the network's highest-scoring prediction. Why: we need both values to count each result. When: once for every image in the current batch.
            table[actual, guess] += 1  # What: adds one to the table cell for that actual/predicted pair. Why: this builds the confusion table and counts matches. When: once for every test image.

print(f"Test accuracy: {table.trace().item() / table.sum().item():.2%}")  # What: divides correct predictions by all predictions and prints a percentage. Why: this gives a simple measure of final test performance. When: after every test image has been counted.
print(table)  # What: prints the 10-by-10 confusion table. Why: rows show actual digits and columns show predicted digits. When: after the accuracy print, once the table is complete.