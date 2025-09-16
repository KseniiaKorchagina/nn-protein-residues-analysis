import os
import argparse
import shutil
import mlflow
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from datetime import datetime
from tensorflow.keras.callbacks import Callback
from tensorflow.keras import layers, Model

from utils.data_utils import load_data, cluster_and_aggregate_blocks_by_threshold
from utils.data_utils import compute_block_correlation, mask_zero_features
from utils.data_utils import aggregate_blocks_with_fixed_blocks

from utils.plot_utils import log_and_plot_correlations, plot_correlation_matrix
from utils.plot_utils import plot_train_val_metrics, plot_block_fi

from utils.model_utils import create_cnn1, create_cnn2, create_combined_model 
from utils.model_utils import LossThresholdStop, evaluate_individual_cnn_contributions

from utils.fi_utils import feature_importance_with_blocks

# ------------------- Input Files and Parameters ---------
seq_file = "../input_data/sequence_features.h5"
dist_file = "../input_data/qm_distances_10.h5"
num_classes = 5        # number of classes to create labels
group_size = 9         # number of samples (trajectories) per class to create labels

# ------------------- Argument Parser --------------------
def parse_arguments():
    parser = argparse.ArgumentParser(description="Run ML pipeline with MLflow tracking.")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory to save outputs")
    parser.add_argument("--runs_dir", type=str, default="mlruns", help="Directory for MLflow runs")
    parser.add_argument("--experiment_name", type=str, default="MyExperiment", help="MLflow experiment name")
    parser.add_argument("--run_number", type=int, required=True, help="Run number for logging")
    return parser.parse_args()


# ------------------- Main Function --------------------
def main():
    args = parse_arguments()
    output_dir = args.output_dir
    runs_dir = args.runs_dir
    experiment_name = args.experiment_name
    run_number = args.run_number

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("weights_and_models", exist_ok=True)  # for model weights
    weights_dir = "weights_and_models"
    
    # Define hyperparameters
    kernel_size_cnn1 = 3
    kernel_size_cnn2 = 10
    filters1 = 32
    filters2 = 64
    dense_units = 128
    batch_size = 12
    epochs = 35
    learning_rate = 0.001

    # Setup MLflow
    mlflow.set_experiment(experiment_name)
    run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        # Set tags
        mlflow.set_tag("run_number", run_number)
        mlflow.set_tag("x2_data_cutoff_distance", 10)
#        mlflow.set_tag("num_qm_features", 189)

        # Log hyperparameters
        mlflow.log_params({
            "kernel_size_cnn1": kernel_size_cnn1,
            "kernel_size_cnn2": kernel_size_cnn2,
            "filters1": filters1,
            "filters2": filters2,
            "dense_units": dense_units,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate
        })

# ------------------- Load and preprocess data ----------
        # Load data
        (full_x1, full_x2,
         x1_train, x1_test,
         x2_train, x2_test,
         feature_names) = load_data(seq_file, dist_file, train_ratio=0.8)

        # Shape of sequential data
        input_shape1 = x1_train.shape[1:]
       
        # Cluster and aggregate the full and test sets
        x2_blocks, blocks = cluster_and_aggregate_blocks_by_threshold(full_x2, feature_names, distance_threshold=0.15)
        
        # Compute correlation between blocks
        corr_blocks = compute_block_correlation(x2_blocks)
        print("Block correlation matrix shape:", corr_blocks.shape)

        # Plot and log correlations
        # Block correlation matrix
        plot_correlation_matrix(corr_blocks, title="Block-Averaged Feature Correlation",
                                output_dir=args.output_dir, run_id=run_id)

        # Raw correlation matrix
        plot_correlation_matrix(np.corrcoef(x2_blocks.reshape(-1, x2_blocks.shape[-1]).T),
                                title="Raw Feature Correlation",
                                output_dir=args.output_dir, run_id=run_id)

        # Plot and log correlations 
        log_and_plot_correlations(x2_data=x2_blocks, corr_blocks=corr_blocks, 
                          run_id=run_id, output_dir=args.output_dir, prefix="X2")

        # Mask X1 features 
        masked_x1_input, feature_mask = mask_zero_features(full_x1)

        # Print out shapes 
        print("x2_blocks shape:", x2_blocks.shape)
        input_shape1 = masked_x1_input.shape[1:]  # shape for CNN1
        input_shape2 = x2_blocks.shape[1:]        # shape for CNN2

        print("Input shape for CNN1:", input_shape1)
        print("Input shape for CNN2:", input_shape2)
        
        # Create labels
        y_labels = np.array([i for i in range(num_classes) for _ in range(group_size)])
        print("Labels:", y_labels) 

        # Split train/validation sets 
        x1_train, x1_val, x2_train, x2_val, y_train, y_val = train_test_split(
            masked_x1_input, x2_blocks, y_labels,
            test_size=0.3, random_state=42, stratify=y_labels
        )

        # Convert to float32 for TensorFlow 
        x1_train = x1_train.astype('float32')
        x1_val = x1_val.astype('float32')
        x2_train = x2_train.astype('float32')
        x2_val = x2_val.astype('float32')
        y_train = y_train.astype('float32')
        y_val = y_val.astype('float32')

        print("Train sizes:", x1_train.shape, x2_train.shape, y_train.shape)
        print("Validation sizes:", x1_val.shape, x2_val.shape, y_val.shape)

        # Aggregate the test set using blocks defined on full data 
        x2_blocks_test = aggregate_blocks_with_fixed_blocks(x2_test, blocks)

        print("Test sizes:", x1_test.shape, x2_blocks_test.shape)

# ------------------- Build and pre-train CNN1 model ----

        # Create CNN1 model using hyperparameters defined in mlflow 
        cnn1_pretrain = create_cnn1(
            input_shape=input_shape1,
            kernel_size=kernel_size_cnn1,
            filters1=filters1,
            filters2=filters2,
            dense_units=dense_units
        )
        
        # Add a temporary output head for classification of CNN1 alone
        pretrain_output = layers.Dense(num_classes, activation='softmax')(cnn1_pretrain.output)
        cnn1_pretrain_model = Model(cnn1_pretrain.input, pretrain_output)
        
        # Compile the pretraining CNN1 model
        cnn1_pretrain_model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Print out the pretrained model
        cnn1_pretrain_model.summary()

        # Train CNN1 alone 
        history_cnn1 = cnn1_pretrain_model.fit(
            x1_train,          # only the input for CNN1
            y_train,
            epochs=60,
            batch_size=batch_size,
            validation_data=(x1_val, y_val),  # use validation set here
            shuffle=True,
            verbose=1
        )

        # Define the path to save weights 
        cnn1_weights_path = os.path.join(weights_dir, "cnn1_pretrained.weights.h5")

        # Save the pretrained CNN1 weights
        cnn1_pretrain.save_weights(cnn1_weights_path)

        print(f"CNN1 pretrained weights saved to: {cnn1_weights_path}")

# ------------------- Build CNN1 and CNN2 models --------

        cnn1_model = create_cnn1(
            input_shape=input_shape1,
            kernel_size=kernel_size_cnn1,
            filters1=filters1,
            filters2=filters2,
            dense_units=dense_units
        )
        
        cnn2_model = create_cnn2(
            input_shape=input_shape2,
            kernel_size=kernel_size_cnn2,
            filters1=filters1,
            filters2=filters2,
            dense_units=dense_units,
            l2_strength=0.001
        )

# --------------- Build, train, evoluate Combined model -
        
        combined_model, logits_model = create_combined_model(cnn1_model, cnn2_model, num_classes)

        # Compile the combined model
        combined_model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',  # Use 'categorical_crossentropy' if labels are one-hot
            metrics=['accuracy']
        )

        # Print the model summary
        combined_model.summary()

        # Set up early stopping callback
        loss_stop_callback = LossThresholdStop(threshold=0.3, monitor='val_loss')

        history = combined_model.fit(
           [x1_train, x2_train],   # two input sets
            y_train,                 # labels
            epochs=epochs,           # number of epochs defined in mlflow
            batch_size=batch_size,   # batch size defined in mlflow
            validation_data=([x1_val, x2_val], y_val),  # use the validation set defined in split
            shuffle=True,            # shuffle training data each epoch
            verbose=1,               # print progress
            callbacks=[loss_stop_callback]  # early stopping
        )

        # Evaluate on test set 
        test_loss, test_accuracy = combined_model.evaluate([x1_val, x2_val], y_val, verbose=1)
        print(f"Val Loss: {test_loss:.4f}, Val Accuracy: {test_accuracy:.4f}")

        # Predict logits
        logits = logits_model.predict([x1_val, x2_val], batch_size=batch_size)

        # Print first 10 samples for inspection
        for i, logit in enumerate(logits[:10]):
            print(f"Sample {i} logits: {logit}")

        # Predicted classes
        pred_classes = np.argmax(logits, axis=1)
        true_classes = y_val
        for i in range(len(pred_classes)):
            print(f"Sample {i} - Predicted: {pred_classes[i]}, True: {true_classes[i]}")

        # Convert logits to probabilities using softmax
        import scipy.special
        probs = scipy.special.softmax(logits, axis=1)
        print("First 5 probability distributions:\n", probs[:5])

        # Log metrics and save the combined model with mlflow
        combined_model_path = os.path.join("weights_and_models", f"combined_model_run{run_number}.h5")
        combined_model.save(combined_model_path)
        mlflow.log_artifact(combined_model_path)

        combined_weights_path = os.path.join("weights_and_models", f"combined_model_run{run_number}.weights.h5")
        combined_model.save_weights(combined_weights_path)
        mlflow.log_artifact(combined_weights_path)

        mlflow.log_metric("val_loss", test_loss)
        mlflow.log_metric("val_accuracy", test_accuracy)

        logits_path = os.path.join(output_dir, f"logits_run{run_number}.npy")
        np.save(logits_path, logits)
        mlflow.log_artifact(logits_path)

        pred_path = os.path.join(output_dir, f"pred_classes_run{run_number}.txt")
        np.savetxt(pred_path, pred_classes, fmt="%d")
        mlflow.log_artifact(pred_path)

        # Plot metrics
        plot_train_val_metrics(history, output_dir=args.output_dir, run_id=run_id)

# ------------------- Evaluate Each Model Individualy ----

        cnn1_acc, cnn2_acc = evaluate_individual_cnn_contributions(
            combined_model=combined_model,
            x1_test=x1_val,
            x2_test=x2_val,
            y_test=y_val,
            input_shape1=input_shape1,
            input_shape2=input_shape2,
            run_id=run_id
        )

# ------------------- Compute Block Feature Importance ----

        blocks_for_fi = [[i] for i in range(x2_val.shape[2])]

        # Compute block FI
        df_block_fi = feature_importance_with_blocks(
            model=combined_model,
            x1=x1_val,
            x2=x2_val,
            y_true=y_val,
            blocks=blocks_for_fi,
            x2_feature_names=feature_names
        )

        # Plot top block importances
        plot_block_fi(df_block_fi, run_id=run_id, output_dir=args.output_dir, top_n=15)

if __name__ == "__main__":
    main()
