from model import build_model  # What: loads our function from model.py. Why: it builds the network. When: once, when this file starts.

model = build_model()  # What: builds a new, untrained network. Why: we need one to look at. When: once, when test.py runs.
print(model)  # What: shows the network's layers on the screen. Why: lets us check its structure. When: once, after the network is built.
