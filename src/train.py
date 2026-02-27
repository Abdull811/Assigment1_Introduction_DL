
import argparse
import numpy as np
import json
from src.utils.data_loader import load_data
from src.ann.neural_network import NeuralNetwork
from src.ann.optimizers import SGD, Adam

def one_hot(y):
    return np.eye(10)[y]

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", required=True,
                        choices=["mnist", "fashion_mnist"])
    parser.add_argument("-e","--epochs", type=int, required=True)
    parser.add_argument("-b", "--batch_size", type=int, required=True)
    parser.add_argument("-l","--loss", required=True,choices = ["cross_entropy", "mse"])
    parser.add_argument("-o","--optimizer", required=True, choices=["sgd", "adam"])
    parser.add_argument("-a","--activation", required=True,
                        choices=["relu", "sigmoid", "tanh"])
    parser.add_argument("-lr", "--learning_rate", type=float, required=True)
    parser.add_argument("-wd", "--weight_decay", type=float, required=True)
    parser.add_argument("-nhl", "--num_layers",type=int, required=True)
    parser.add_argument("-sz", "--hidden_size", nargs="+", type=int, required=True )
    parser.add_argument("-wi","--weight_init", default="xavier", choices=["random","xavier"])
    parser.add_argument("--model_save_path",default="best_model.npy")
    return parser.parse_args()


def main():
    args = parse_arguments()

    # Load dataset
    x_train, y_train, x_val, y_val, x_test, y_test = load_data(args.dataset)
    y_train = one_hot(y_train)
    y_val = one_hot(y_val)
    # Neural network model
    model = NeuralNetwork(input_dim = 784, hidden_sizes=args.hidden_size,
            activation=args.activation, weight_init=args.weight_init, loss = args.loss)

    # Optimizer
    if args.optimizer == "sgd":
      optimizer = SGD(args.learning_rate)
    else:
      optimizer =  Adam(args.learning_rate)

    # Training
    best_val_acc = 0
    for epoch in range(args.epochs):
        indices = np.random.permutation(x_train.shape[0])
        x_train = x_train[indices]
        y_train = y_train[indices]
        for i in range(0, x_train.shape[0], args.batch_size):
            x_batch = x_train[i:i + args.batch_size]
            y_batch = y_train[i:i + args.batch_size]

            y_pred = model.forward(x_batch) # forward pass
            loss = model.loss_fn.forward(y_batch, y_pred) # Compute loss

            model.backward(args.weight_decay) # Backward pass
            optimizer.update(model.layers) # update weights

        # Validatio Accuracy
        val_pred = model.forward(x_val)
        val_labels = np.argmax(val_pred, axis=1)
        true_labels = np.argmax(y_val, axis=1)
        val_acc = np.mean(val_labels == true_labels)    

        print(f"Epoch {epoch+1}/{args.epochs}"  f" Loss:{loss:.4f}"  f"Val Acc : {val_acc:.4f}")
        if val_acc > best_val_acc:
           best_val_acc = val_acc
           weights = []
           for f in model.layers:
               weights.append({"w": f.w.copy(), "b": f.b.copy()})
           np.save(args.model_save_path, weights, allow_pickle=True) # Save model

    print("Training complete!")

if __name__ == '__main__':
    main()
