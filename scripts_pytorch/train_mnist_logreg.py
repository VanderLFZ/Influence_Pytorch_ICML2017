import numpy as np
import torch
import os
import sys
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from influence_pytorch.logistic_regression import LogisticRegressionModel
from scripts_pytorch.load_mnist import load_mnist


def test_retraining(model, test_idx, num_to_remove=500, remove_type='maxinf', random_seed=0):
    np.random.seed(random_seed)

    print(f"\nTesting retraining for test point {test_idx}")
    print(f"Test label: {model.data_sets.test.labels[test_idx]}")

    test_x = model.data_sets.test.x[test_idx:test_idx+1]
    test_y = model.data_sets.test.labels[test_idx:test_idx+1]

    with torch.no_grad():
        original_test_loss = model.get_loss(test_x, test_y, reduction='mean').item()

    print(f"Original test loss: {original_test_loss:.8f}")

    # Select which training points to remove
    if remove_type == 'random':
        indices_to_remove = np.random.choice(model.num_train_examples, size=num_to_remove, replace=False)

        print(f"Computing influence using CG")
        predicted_loss_diffs = model.get_influence_on_test_loss(
            test_indices=[test_idx],
            train_indices=indices_to_remove,
            approx_type='cg',
            approx_params={},
            force_refresh=False
        )
    elif remove_type == 'maxinf':
        all_train_indices = np.arange(model.num_train_examples)
        predicted_loss_diffs_all = model.get_influence_on_test_loss(
            test_indices=[test_idx],
            train_indices=all_train_indices,
            approx_type='cg',
            approx_params={},
            force_refresh=False
        )

        # Select points with highest absolute influence
        sorted_indices = np.argsort(np.abs(predicted_loss_diffs_all))[-num_to_remove:]
        indices_to_remove = all_train_indices[sorted_indices]
        predicted_loss_diffs = predicted_loss_diffs_all[sorted_indices]

    else:
        raise ValueError(f"Unknown remove_type: {remove_type}")

    actual_loss_diffs = np.zeros(len(indices_to_remove))

    for i, idx in tqdm(enumerate(indices_to_remove), total=len(indices_to_remove), desc="Retraining"):
        retrained_model = model.retrain_without_point(idx, max_lbfgs_iter=1000)

        retrained_model.eval()
        with torch.no_grad():
            test_x_torch = torch.from_numpy(test_x).float().to(model.device)
            test_y_torch = torch.from_numpy(test_y).long().to(model.device)
            logits = retrained_model(test_x_torch)
            new_test_loss = torch.nn.functional.cross_entropy(logits, test_y_torch).item()

        actual_loss_diffs[i] = new_test_loss - original_test_loss

    from scipy.stats import pearsonr
    corr = pearsonr(actual_loss_diffs, predicted_loss_diffs)[0]
    print(f"\nCorrelation between actual and predicted: {corr:.4f}")

    return actual_loss_diffs, predicted_loss_diffs, indices_to_remove


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    data_sets = load_mnist(data_dir)

    num_classes = 10
    input_dim = data_sets.train.x.shape[1]
    weight_decay = 0.01

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'output_pytorch')
    os.makedirs(output_dir, exist_ok=True)

    model = LogisticRegressionModel(
        input_dim=input_dim,
        num_classes=num_classes,
        data_sets=data_sets,
        weight_decay=weight_decay,
        output_dir=output_dir,
        model_name='mnist_logreg_pytorch'
    )

    model.train_model(max_lbfgs_iter=1000, lr=1.0, verbose=True)

    checkpoint_path = os.path.join(output_dir, 'mnist_logreg_pytorch.pt')
    model.save_checkpoint(checkpoint_path)

    # Test influence functions using retraining
    test_idx = 8
    actual_loss_diffs, predicted_loss_diffs_cg, indices_to_remove = test_retraining(
        model,
        test_idx=test_idx,
        num_to_remove=500,
        remove_type='maxinf',
        random_seed=0
    )

    # Compute LiSSA approximation
    np.random.seed(17)
    predicted_loss_diffs_lissa = model.get_influence_on_test_loss(
        test_indices=[test_idx],
        train_indices=indices_to_remove,
        approx_type='lissa',
        approx_params={
            'scale': 25,
            'recursion_depth': 5000,
            'damping': 0,
            'batch_size': 1,
            'num_samples': 10
        },
        force_refresh=True
    )

    output_file = os.path.join(output_dir, 'mnist_logreg_pytorch_retraining-500.npz')
    np.savez(
        output_file,
        actual_loss_diffs=actual_loss_diffs,
        predicted_loss_diffs_cg=predicted_loss_diffs_cg,
        predicted_loss_diffs_lissa=predicted_loss_diffs_lissa,
        indices_to_remove=indices_to_remove
    )

    from scipy.stats import pearsonr
    print("\nSummary:")
    print(f"Correlation (CG):    {pearsonr(actual_loss_diffs, predicted_loss_diffs_cg)[0]:.4f}")
    print(f"Correlation (LiSSA): {pearsonr(actual_loss_diffs, predicted_loss_diffs_lissa)[0]:.4f}")


if __name__ == '__main__':
    main()
