
import argparse
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.utils.data_loader import load_data
from src.ann.neural_network import NeuralNetwork

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", required=True)
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("-b", "--batch_size", type=int, default=64)
    parser.add_argument("-sz", "--hidden_size", nargs="+", type=int, required=True)
    parser.add_argument("-a","--activation")
    parser.add_argument("-l","--loss")
    parser.add_argument("-wi", "--weight_init", default="xavier")

    return parser.parse_args()

def load_model(args):
    hidden_sizes = args.hidden_size + [10]
    model = NeuralNetwork(input_dim=784, hidden_sizes = hidden_sizes,
                          activation=args.activation, weight_init=args.weight_init,
                          loss=args.loss)
    layers_data = np.load(args.model_path, allow_pickle=True) # load weight
  
    for i, f in enumerate(model.layers):
       f.w = layers_data[i]["w"]
       f.b = layers_data[i]["b"]

    return model

def evaluate_model(model, x_test, y_test):
    logits = model.forward(x_test)
    y_pred = np.argmax(logits, axis=1) # Predict class
    loss = model.loss_fn.forward(np.eye(10)[y_test], logits)

    #Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    return {"loss": loss, "accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1}

def main():
    args = parse_arguments()

    # load dataset
    x_train, y_train, x_val, y_val, x_test, y_test = load_data(args.dataset)
    # load trained model
    model = load_model(args)

    results = evaluate_model(model, x_test, y_test) # Evaluate
    print("Evaluation complete!")
    print(results)

    return results

if __name__ == '__main__':
    main()
