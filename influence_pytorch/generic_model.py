import numpy as np
import torch
import torch.nn as nn
import os
import time
from scipy.sparse.linalg import cg, LinearOperator
from tqdm import tqdm

from .hessians import hessian_vector_product, flatten_params, unflatten_params


class GenericModel:
    def __init__(self, model, data_sets, device='cuda' if torch.cuda.is_available() else 'cpu',
                 damping=0.01, output_dir='output', model_name='model'):

        self.model = model.to(device)
        self.data_sets = data_sets
        self.device = device
        self.damping = damping
        self.output_dir = output_dir
        self.model_name = model_name
        self.num_train_examples = data_sets.train.num_examples

        os.makedirs(output_dir, exist_ok=True)

    def get_loss(self, x, y, reduction='mean'):
        x = torch.from_numpy(x).float().to(self.device)
        y = torch.from_numpy(y).long().to(self.device)

        logits = self.model(x)
        loss = nn.functional.cross_entropy(logits, y, reduction=reduction)
        return loss

    def get_total_loss(self, x, y, weight_decay=0.01):
        loss = self.get_loss(x, y, reduction='mean')

        l2_reg = 0
        for param in self.model.parameters():
            l2_reg += torch.sum(param ** 2)

        total_loss = loss + 0.5 * weight_decay * l2_reg
        return total_loss

    def get_grad_loss(self, x, y, weight_decay=0.01):
        self.model.zero_grad()
        loss = self.get_total_loss(x, y, weight_decay)
        grads = torch.autograd.grad(loss, self.model.parameters(), create_graph=False)
        return [g.detach() for g in grads]

    def minibatch_hvp(self, v, batch_size=None):
        if batch_size is None or batch_size >= self.num_train_examples:
            # Compute on full dataset
            self.model.zero_grad()
            loss = self.get_total_loss(self.data_sets.train.x, self.data_sets.train.labels)
            hvp = hessian_vector_product(loss, list(self.model.parameters()), v)
            hvp = [h.detach() for h in hvp]
        else:
            # Compute in mini-batches
            num_batches = int(np.ceil(self.num_train_examples / batch_size))
            hvp = None

            for i in range(num_batches):
                start = i * batch_size
                end = min((i + 1) * batch_size, self.num_train_examples)

                batch_x = self.data_sets.train.x[start:end]
                batch_y = self.data_sets.train.labels[start:end]

                self.model.zero_grad()
                loss = self.get_total_loss(batch_x, batch_y)
                batch_hvp = hessian_vector_product(loss, list(self.model.parameters()), v)
                batch_hvp = [h.detach() for h in batch_hvp]

                if hvp is None:
                    hvp = [h / num_batches for h in batch_hvp]
                else:
                    hvp = [a + b / num_batches for a, b in zip(hvp, batch_hvp)]

        hvp = [h + self.damping * vi for h, vi in zip(hvp, v)]

        return hvp

    def get_inverse_hvp_cg(self, v, verbose=False, max_iter=100, tol=1e-8):
        v_flat = flatten_params(v).cpu().numpy()

        # Define matrix-vector product function for CG
        def hvp_fn(x):
            x_list = unflatten_params(torch.from_numpy(x).float().to(self.device), v)
            hvp = self.minibatch_hvp(x_list)
            return flatten_params(hvp).cpu().numpy()

        if verbose:
            print("Starting Conjugate Gradient")

        n = len(v_flat)
        hessian_op = LinearOperator((n, n), matvec=hvp_fn)

        # Solve Hx = v using CG
        start_time = time.time()
        inverse_hvp_flat, info = cg(
            A=hessian_op,
            b=v_flat,
            maxiter=max_iter,
            atol=tol  # Use atol (absolute tolerance)
        )
        duration = time.time() - start_time

        if verbose:
            print(f"CG converged in {duration:.2f}s with info={info}")
            if info > 0:
                print(f"CG did not converge, stopped after {info} iterations")

        inverse_hvp = unflatten_params(torch.from_numpy(inverse_hvp_flat).float().to(self.device), v)
        return inverse_hvp

    def get_inverse_hvp_lissa(self, v, scale=25, recursion_depth=5000, damping=0,
                              batch_size=1, num_samples=10, verbose=False):

        if verbose:
            print(f"Starting LiSSA with {num_samples} samples, recursion depth {recursion_depth}")

        inverse_hvp = None

        for i in tqdm(range(num_samples), desc="LiSSA Samples") if verbose else range(num_samples):
            cur_estimate = [torch.zeros_like(vi) for vi in v]

            for j in range(recursion_depth):
                indices = np.random.choice(self.num_train_examples, size=batch_size, replace=False)
                batch_x = self.data_sets.train.x[indices]
                batch_y = self.data_sets.train.labels[indices]

                self.model.zero_grad()
                loss = self.get_total_loss(batch_x, batch_y)
                hvp = hessian_vector_product(loss, list(self.model.parameters()), cur_estimate)
                hvp = [h.detach() for h in hvp]

                cur_estimate = [
                    vi + (1 - damping) * est - h / scale
                    for vi, est, h in zip(v, cur_estimate, hvp)
                ]

            if inverse_hvp is None:
                inverse_hvp = [e / scale for e in cur_estimate]
            else:
                inverse_hvp = [a + e / scale for a, e in zip(inverse_hvp, cur_estimate)]

        inverse_hvp = [h / num_samples for h in inverse_hvp]

        return inverse_hvp

    def get_inverse_hvp(self, v, approx_type='cg', approx_params=None, verbose=False):
        if approx_params is None:
            approx_params = {}

        if approx_type == 'cg':
            return self.get_inverse_hvp_cg(v, verbose=verbose, **approx_params)
        elif approx_type == 'lissa':
            return self.get_inverse_hvp_lissa(v, verbose=verbose, **approx_params)
        else:
            raise ValueError(f"Unknown approx_type: {approx_type}")

    def get_influence_on_test_loss(self, test_indices, train_indices,
                                   approx_type='cg', approx_params=None,
                                   force_refresh=False, weight_decay=0.01):
        """
        Compute influence of training points on test loss.

        Args:
            test_indices: List of test point indices
            train_indices: List of training point indices to compute influence for
            approx_type: Method for computing inverse HVP
            approx_params: Parameters for inverse HVP computation
            force_refresh: Force recomputation even if cached
            weight_decay: Weight decay for regularization

        Returns:
            Array of predicted loss differences (influence scores)
        """
        if approx_params is None:
            approx_params = {}

        # Compute test gradient
        test_x = self.data_sets.test.x[test_indices]
        test_y = self.data_sets.test.labels[test_indices]

        print(f"Computing test gradient for {len(test_indices)} test points")
        test_grad = self.get_grad_loss(test_x, test_y, weight_decay=weight_decay)
        test_grad_norm = torch.sqrt(sum(torch.sum(g ** 2) for g in test_grad)).item()
        print(f"Norm of test gradient: {test_grad_norm:.8f}")

        # Compute inverse HVP
        test_desc = '-'.join(map(str, test_indices)) if len(test_indices) <= 5 else f"{len(test_indices)}pts"
        cache_file = os.path.join(
            self.output_dir,
            f"{self.model_name}-{approx_type}-test-{test_desc}.pt"
        )

        if os.path.exists(cache_file) and not force_refresh:
            print(f"Loading inverse HVP from {cache_file}")
            inverse_hvp = torch.load(cache_file)
        else:
            print(f"Computing inverse HVP using {approx_type}")
            start_time = time.time()
            inverse_hvp = self.get_inverse_hvp(test_grad, approx_type, approx_params, verbose=True)
            duration = time.time() - start_time
            print(f"Inverse HVP took {duration:.2f}s")

            torch.save(inverse_hvp, cache_file)
            print(f"Saved inverse HVP to {cache_file}")

        # Compute influence for each training point
        print(f"Computing influence for {len(train_indices)} training points")
        predicted_loss_diffs = np.zeros(len(train_indices))

        for i, train_idx in tqdm(enumerate(train_indices), total=len(train_indices), desc="Computing Influence"):
            train_x = self.data_sets.train.x[train_idx:train_idx+1]
            train_y = self.data_sets.train.labels[train_idx:train_idx+1]

            train_grad = self.get_grad_loss(train_x, train_y, weight_decay=weight_decay)

            # Influence = (1/n) * inverse_hvp · train_grad
            influence = sum(
                torch.sum(inv_h * train_g)
                for inv_h, train_g in zip(inverse_hvp, train_grad)
            ).item()

            predicted_loss_diffs[i] = influence / self.num_train_examples

        return predicted_loss_diffs

    def save_checkpoint(self, path):
        """Save model checkpoint."""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")

    def load_checkpoint(self, path):
        """Load model checkpoint."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from {path}")
