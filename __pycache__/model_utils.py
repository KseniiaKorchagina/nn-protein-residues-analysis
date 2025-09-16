import tensorflow as tf
import numpy as np
import mlflow
from tensorflow.keras import layers, Model, Input, regularizers
from tensorflow.keras.callbacks import Callback
from sklearn.metrics import accuracy_score
from tensorflow.keras import backend as K

def create_cnn1(input_shape, kernel_size=10, filters1=16, filters2=32, dense_units=128):
    """
    Create a 1D CNN model for processing sequence/residue features.

    Parameters
    ----------
    input_shape : tuple
        Shape of the input data (timesteps, features).
    kernel_size : int, optional (default=10)
        Size of the convolution kernels.
    filters1 : int, optional (default=16)
        Number of filters in the first Conv1D layer.
    filters2 : int, optional (default=32)
        Number of filters in the second Conv1D layer.
    dense_units : int, optional (default=128)
        Number of units in the dense layer after flattening.

    Returns
    -------
    model : tensorflow.keras.Model
        Keras model representing the CNN.
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(filters1, kernel_size=kernel_size, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(filters2, kernel_size=kernel_size, activation='relu', padding='same')(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(dense_units, activation='relu')(x)
    model = Model(inputs, x, name="CNN1")
    return model

def create_cnn2(input_shape, kernel_size=3, filters1=32, filters2=64, dense_units=128, l2_strength=0.001):
    """
    Create a 1D CNN model for processing block-aggregated QM features.

    Parameters
    ----------
    input_shape : tuple
        Shape of the input data (timesteps, features).
    kernel_size : int, optional (default=3)
        Size of the convolution kernels.
    filters1 : int, optional (default=32)
        Number of filters in the first Conv1D layer.
    filters2 : int, optional (default=64)
        Number of filters in the second Conv1D layer.
    dense_units : int, optional (default=128)
        Number of units in the dense layer after flattening.
    l2_strength : float, optional (default=0.001)
        L2 regularization strength for Conv1D and Dense layers.

    Returns
    -------
    model : tensorflow.keras.Model
        Keras model representing CNN2.
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(filters1, kernel_size=kernel_size, activation='relu',
                      kernel_regularizer=regularizers.l2(l2_strength), padding='same')(inputs)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(filters2, kernel_size=kernel_size, activation='relu',
                      kernel_regularizer=regularizers.l2(l2_strength), padding='same')(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(dense_units, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_strength))(x)
    model = Model(inputs, x, name="CNN2")
    return model

def create_combined_model(cnn1, cnn2, num_classes):
    """
    Combine two pretrained CNN models into a single model for classification.

    Parameters
    ----------
    cnn1 : tensorflow.keras.Model
        Pretrained CNN1 model for sequence/residue features.
    cnn2 : tensorflow.keras.Model
        CNN2 model for block-aggregated QM features.
    num_classes : int
        Number of classes for the final classification task.

    Returns
    -------
    model : tensorflow.keras.Model
        Combined model with softmax output.
    logits_model : tensorflow.keras.Model
        Model that outputs the logits (pre-softmax) for advanced use.
    """
    # Inputs for the two feature sets
    input1 = cnn1.input
    input2 = cnn2.input

    # Get outputs from the two CNNs
    output1 = cnn1(input1)
    output2 = cnn2(input2)

    # Concatenate the outputs
    combined = layers.concatenate([output1, output2])

    # Fully connected layers for classification
    x = layers.Dense(64, activation='relu', name="combined_dense1")(combined)
    x = layers.Dropout(0.5, name="combined_dropout")(x)

    # Get logits
    logits = layers.Dense(num_classes, activation=None, name="logits")(x)

    # Softmax output
    softmax_output = layers.Activation("softmax", name="final_output")(logits)

    # Create the combined model and logits model
    model = Model([input1, input2], softmax_output, name="CombinedModel")
    logits_model = Model([input1, input2], logits, name="LogitsModel")
    return model, logits_model

class LossThresholdStop(Callback):
    """
    Stop training when the monitored loss falls below a given threshold.

    Parameters
    ----------
    threshold : float, default=0.3
        The loss value below which training will stop.
    monitor : str, default='val_loss'
        The metric to monitor (e.g., 'loss' or 'val_loss').
    """
    def __init__(self, threshold=0.3, monitor='val_loss'):
        super().__init__()
        self.threshold = threshold
        self.monitor = monitor

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss_value = logs.get(self.monitor)
        if loss_value is not None and loss_value < self.threshold:
            print(f"\nStopping training: {self.monitor} < {self.threshold}")
            self.model.stop_training = True

def evaluate_individual_cnn_contributions(combined_model, x1_test, x2_test, y_test,
                                          input_shape1, input_shape2, run_id=None):
    """
    Evaluate contributions of CNN1 and CNN2 individually by zeroing out the other input.
    Prints accuracies for CNN1-only and CNN2-only models.

    Parameters
    ----------
    combined_model : keras.Model
        The trained combined model.
    x1_test : np.ndarray
        Test set for input 1 (CNN1).
    x2_test : np.ndarray
        Test set for input 2 (CNN2).
    y_test : np.ndarray
        True labels for test set (integer labels).
    input_shape1 : tuple
        Shape of input for CNN1.
    input_shape2 : tuple
        Shape of input for CNN2.

    Returns
    -------
    cnn1_acc : float
        Accuracy using CNN1 only.
    cnn2_acc : float
        Accuracy using CNN2 only.
    """

    # Extract layers from the combined model
    cnn1 = combined_model.get_layer("CNN1")
    cnn2 = combined_model.get_layer("CNN2")
    dense1 = combined_model.get_layer("combined_dense1")
    dropout = combined_model.get_layer("combined_dropout")
    final_dense = combined_model.get_layer("final_output")

    # --- CNN1-only model ---
    x1_input = Input(shape=input_shape1, name="x1_only_input")
    cnn1_out = cnn1(x1_input)
    d_cnn2 = cnn2.output_shape[1]
    zeros_out = layers.Lambda(
        lambda t: tf.zeros((tf.shape(t)[0], d_cnn2)),
        output_shape=(d_cnn2,)
    )(cnn1_out)
    # zeros shaped like cnn2 output from original model
#    zeros_out = layers.Lambda(lambda t: tf.zeros_like(cnn2(x1_input)))(cnn1_out)
    merged = layers.Concatenate()([cnn1_out, zeros_out])
    x = dense1(merged)
    x = dropout(x)
    output = final_dense(x)
    model_cnn1_only = Model(inputs=x1_input, outputs=output)

    y_pred1 = model_cnn1_only.predict(x1_test)
    cnn1_acc = accuracy_score(y_test, np.argmax(y_pred1, axis=1))
    print("Accuracy CNN1 only:", cnn1_acc)
    if run_id is not None:
        mlflow.log_metric("cnn1_only_accuracy", cnn1_acc)

    # --- CNN2-only model ---
    x2_input = Input(shape=input_shape2, name="x2_only_input")
    cnn2_out = cnn2(x2_input)
    d_cnn1 = cnn1.output_shape[1]
    zeros_out = layers.Lambda(
        lambda t: tf.zeros((tf.shape(t)[0], d_cnn1)),
        output_shape=(d_cnn1,)
    )(cnn2_out)
#    zeros_out = layers.Lambda(lambda t: tf.zeros_like(cnn1(x2_input)))(cnn2_out)
    merged = layers.Concatenate()([zeros_out, cnn2_out])
    x = dense1(merged)
    x = dropout(x)
    output = final_dense(x)
    model_cnn2_only = Model(inputs=x2_input, outputs=output)

    y_pred2 = model_cnn2_only.predict(x2_test)
    cnn2_acc = accuracy_score(y_test, np.argmax(y_pred2, axis=1))
    print("Accuracy CNN2 only:", cnn2_acc)
    if run_id is not None:
        mlflow.log_metric("cnn2_only_accuracy", cnn2_acc)

    return cnn1_acc, cnn2_acc
