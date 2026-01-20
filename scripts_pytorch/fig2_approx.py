import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import os

sns.set(color_codes=True)


def main():

    logreg_file = '../output_pytorch/mnist_logreg_pytorch_retraining-500.npz'

    # Load logistic regression results
    f = np.load(logreg_file)
    actual_loss_diffs = f['actual_loss_diffs']
    predicted_loss_diffs_cg = f['predicted_loss_diffs_cg']
    predicted_loss_diffs_lissa = f['predicted_loss_diffs_lissa']


    # Compute correlations
    corr_cg = pearsonr(actual_loss_diffs, predicted_loss_diffs_cg)[0]
    corr_lissa = pearsonr(actual_loss_diffs, predicted_loss_diffs_lissa)[0]

    print(f"  Linear (exact - CG):    {corr_cg:.4f}")
    print(f"  Linear (approx - LiSSA): {corr_lissa:.4f}")


    sns.set_style('white')
    fontsize = 16


    fig, axs = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4))
    axs = [axs[0], axs[1]]

    for ax in axs:
        ax.set_aspect('equal')
        ax.set_xlabel('Actual diff in loss', fontsize=fontsize)
        ax.set_xticks(np.arange(-0.06, 0.06, 0.03))
        ax.set_yticks(np.arange(-0.06, 0.06, 0.03))
        ax.set_xlim([-0.05, 0.05])
        ax.set_ylim([-0.05, 0.05])
        ax.plot([-0.05, 0.05], [-0.05, 0.05], 'k-', alpha=0.2, zorder=1)

    axs[0].set_ylabel('Predicted diff in loss', fontsize=fontsize)

    # Plot 1: Linear (exact)
    axs[0].scatter(actual_loss_diffs, predicted_loss_diffs_cg, alpha=0.6, zorder=2)
    axs[0].set_title('Linear (exact)', fontsize=fontsize)
    axs[0].text(0.05, 0.95, f'ρ = {corr_cg:.3f}',
                transform=axs[0].transAxes, fontsize=12,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Plot 2: Linear (approx)
    axs[1].scatter(actual_loss_diffs, predicted_loss_diffs_lissa, alpha=0.6, zorder=2)
    axs[1].set_title('Linear (approx)', fontsize=fontsize)
    axs[1].text(0.05, 0.95, f'ρ = {corr_lissa:.3f}',
                transform=axs[1].transAxes, fontsize=12,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    # Save figure
    output_file = '../output_pytorch/fig2_approx_pytorch.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nFigure saved to: {output_file}")

    plt.show()


if __name__ == '__main__':
    main()
