import matplotlib.pyplot as plt

def plot_curves(train_losses, train_accs):

    plt.figure(figsize=(8,5))
    plt.plot(train_losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("outputs/loss_curve.png")
    plt.close()

    plt.figure(figsize=(8,5))
    plt.plot(train_accs)
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.savefig("outputs/accuracy_curve.png")
    plt.close()