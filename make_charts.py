import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ✅ 학습 결과 수치
epoch_results = [
    (327659.4805, 0.6025, 0.5675),  # Epoch 1
    (0.8541,      0.7250, 0.6500),  # Epoch 2
    (0.7558,      0.7706, 0.6600),  # Epoch 3
    (0.5999,      0.7869, 0.6050),  # Epoch 4
    (0.4849,      0.8538, 0.6050),  # Epoch 5
    (0.5400,      0.8994, 0.6700),  # Epoch 6
    (0.3918,      0.9294, 0.6775),  # Epoch 7
    (0.3418,      0.9387, 0.6700),  # Epoch 8
]

def make_training_chart():
    current_dir = os.path.dirname(os.path.abspath(__file__))

    epochs     = list(range(1, len(epoch_results) + 1))
    train_loss = [r[0] for r in epoch_results]
    train_acc  = [r[1] * 100 for r in epoch_results]
    valid_acc  = [r[2] * 100 for r in epoch_results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('MobileBERT Fine-tuning Results (3-Class)', fontsize=13, fontweight='bold')

    # Loss (Epoch 1 제외)
    axes[0].plot(epochs[1:], train_loss[1:], 'o-', color='#2196F3', linewidth=2, markersize=7, label='Train Loss')
    axes[0].set_title('Training Loss (Epoch 2~8)', fontsize=11)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_xticks(epochs[1:])
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, train_acc, 'o-', color='#4CAF50', linewidth=2, markersize=7, label='Train Acc')
    axes[1].plot(epochs, valid_acc, 's--', color='#FF9800', linewidth=2, markersize=7, label='Valid Acc')
    axes[1].set_title('Training / Validation Accuracy', fontsize=11)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(40, 100)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(current_dir, "chart4_training.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 저장 완료: chart4_training.png")


if __name__ == "__main__":
    make_training_chart()