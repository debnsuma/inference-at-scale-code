"""Round after training, or train with the rounding switched on.

A small network learns to copy a fixed "teacher" network's choice among 10 classes.
  after training    train in floats, then round the weights to a few bits
  during training   do the last 1,000 steps with the rounding inside the forward pass,
                    so the weights settle where rounding hurts least

Rounding has no useful gradient (it is flat almost everywhere), so the backward pass
pretends the rounding was not there. That is the one trick in this file.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from quant import roundtrip
from torch import nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
D, HIDDEN, CLASSES = 32, 64, 10
teacher = nn.Sequential(nn.Linear(D, 48), nn.Tanh(), nn.Linear(48, CLASSES)).to(device)


def batch(n):
    x = torch.randn(n, D, device=device)
    with torch.no_grad():
        return x, teacher(x * 2).argmax(-1)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(D, HIDDEN), nn.Linear(HIDDEN, HIDDEN),
                                     nn.Linear(HIDDEN, CLASSES)])

    def forward(self, x, bits=0):
        for i, layer in enumerate(self.layers):
            w = layer.weight
            if bits:
                rounded = roundtrip(w, bits)  # (out, in), a step per row
                # Forward: the rounded weight. Backward: as if it were w.
                w = w + (rounded - w).detach()
            x = F.linear(x, w, layer.bias)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x


def train(model, steps, bits=0, lr=2e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        x, target = batch(256)
        loss = F.cross_entropy(model(x, bits), target)
        opt.zero_grad()
        loss.backward()
        opt.step()


test_x, test_y = batch(20000)


@torch.no_grad()
def accuracy(model, bits=0):
    return (model(test_x, bits).argmax(-1) == test_y).float().mean().item()


student = Student().to(device)
train(student, 3000)
start = {k: v.clone() for k, v in student.state_dict().items()}  # both roads start here
train(student, 1000, lr=5e-4)  # the float road: 1,000 more steps as they are
floats = {k: v.clone() for k, v in student.state_dict().items()}
base = accuracy(student)
print("trained in floats: picks the teacher's class", round(100 * base, 1), "% of the time")

rows = []
for bits in [4, 3, 2]:
    student.load_state_dict(floats)
    after = accuracy(student, bits)  # the finished float weights, rounded
    student.load_state_dict(start)
    train(student, 1000, bits, lr=5e-4)  # the other road: the same 1,000 steps, with rounding
    during = accuracy(student, bits)
    print(bits, "bits: rounded after training", round(100 * after, 1), "% | trained with rounding",
          round(100 * during, 1), "%")
    rows.append({"bits": bits, "after": after, "during": during})

result = {"float": base, "rows": rows, "train_steps": 3000, "extra_steps": 1000}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
