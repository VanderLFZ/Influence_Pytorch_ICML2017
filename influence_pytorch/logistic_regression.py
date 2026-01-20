import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from .generic_model import GenericModel


class LogisticRegression(nn.Module):

    def __init__(self, input_dim, num_classes):
        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)


class LogisticRegressionModel(GenericModel):
    def __init__(self, input_dim, num_classes, data_sets, weight_decay=0.01,
                 device='cuda' if torch.cuda.is_available() else 'cpu',
                 output_dir='output', model_name='mnist_logreg'):
        model = LogisticRegression(input_dim, num_classes)
        super().__init__(
            model=model,
            data_sets=data_sets,
            device=device,
            damping=0.0,
            output_dir=output_dir,
            model_name=model_name
        )

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.weight_decay = weight_decay

    def train_model(self, max_lbfgs_iter=1000, lr=1.0, verbose=True):
        if verbose:
            print(f"Training logistic regression with LBFGS (max_iter={max_lbfgs_iter})")

        optimizer = optim.LBFGS(
            self.model.parameters(),
            lr=lr,
            max_iter=max_lbfgs_iter,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            history_size=100,
            line_search_fn='strong_wolfe'
        )

        train_x = torch.from_numpy(self.data_sets.train.x).float().to(self.device)
        train_y = torch.from_numpy(self.data_sets.train.labels).long().to(self.device)

        self.n_iter_ = 0

        def closure():
            optimizer.zero_grad()
            logits = self.model(train_x)
            loss = nn.functional.cross_entropy(logits, train_y)
            l2_reg = 0
            for param in self.model.parameters():
                l2_reg += torch.sum(param ** 2)

            total_loss = loss + 0.5 * self.weight_decay * l2_reg
            total_loss.backward()

            self.n_iter_ += 1
            return total_loss

        optimizer.step(closure)

        if verbose:
            print(f'LBFGS training converged after {self.n_iter_} iterations.')
            self.evaluate()

    def evaluate(self):
        self.model.eval()

        with torch.no_grad():
            # Train set
            train_x = torch.from_numpy(self.data_sets.train.x).float().to(self.device)
            train_y = torch.from_numpy(self.data_sets.train.labels).long().to(self.device)
            train_logits = self.model(train_x)
            train_pred = torch.argmax(train_logits, dim=1)
            train_acc = (train_pred == train_y).float().mean().item()
            train_loss = nn.functional.cross_entropy(train_logits, train_y).item()

            # Test set
            test_x = torch.from_numpy(self.data_sets.test.x).float().to(self.device)
            test_y = torch.from_numpy(self.data_sets.test.labels).long().to(self.device)
            test_logits = self.model(test_x)
            test_pred = torch.argmax(test_logits, dim=1)
            test_acc = (test_pred == test_y).float().mean().item()
            test_loss = nn.functional.cross_entropy(test_logits, test_y).item()

        print(f"Train: loss = {train_loss:.6f}, accuracy = {train_acc:.4f}")
        print(f"Test:  loss = {test_loss:.6f}, accuracy = {test_acc:.4f}")

        self.model.train()

    def retrain_without_point(self, idx_to_remove, max_lbfgs_iter=1000, lr=1.0):
        new_model = LogisticRegression(self.input_dim, self.num_classes).to(self.device)

        mask = np.ones(self.num_train_examples, dtype=bool)
        mask[idx_to_remove] = False

        train_x_subset = torch.from_numpy(self.data_sets.train.x[mask]).float().to(self.device)
        train_y_subset = torch.from_numpy(self.data_sets.train.labels[mask]).long().to(self.device)

        optimizer = optim.LBFGS(
            new_model.parameters(),
            lr=lr,
            max_iter=max_lbfgs_iter,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            history_size=100,
            line_search_fn='strong_wolfe'
        )

        def closure():
            optimizer.zero_grad()
            logits = new_model(train_x_subset)
            loss = nn.functional.cross_entropy(logits, train_y_subset)

            l2_reg = 0
            for param in new_model.parameters():
                l2_reg += torch.sum(param ** 2)

            total_loss = loss + 0.5 * self.weight_decay * l2_reg
            total_loss.backward()
            return total_loss

        optimizer.step(closure)

        return new_model
