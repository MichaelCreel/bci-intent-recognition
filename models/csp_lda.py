################################################################################
# CSP + LDA Model with Temperature Scaling
################################################################################

import numpy as np
import torch
import torch.nn as nn
import torch.serialization
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from mne.decoding import CSP
from sklearn.model_selection import train_test_split
from models.temperature_scaler import TemperatureScaler

class CSP_LDA_Model:
    # Initialize the model with:
    # - n_components: number of CSP components to use for LDA (half go to each class)
    def __init__(self, n_components = 6):
        self.n_components = n_components
        self.csp = None
        self.lda = None
        self.scaler = None

    # Normalize data
    def _normalize(self, X):
        mean = X.mean(axis = -1, keepdims = True)
        std = X.std(axis = -1, keepdims = True) + 1e-6
        return (X - mean) / std

    # Train the model with given data and labels
    def fit(self, X, y):
        np.random.seed(50)
        torch.manual_seed(50)

        X = self._normalize(X)

        #Split for calibration
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size = 0.2, stratify = y
        )

        # CSP
        self.csp = CSP(n_components = self.n_components, log = True)
        X_train_csp = self.csp.fit_transform(X_train, y_train)
        X_val_csp = self.csp.transform(X_val)

        # LDA
        self.lda = LinearDiscriminantAnalysis()
        self.lda.fit(X_train_csp, y_train)

        # Validation logits
        logits_val = self.lda.decision_function(X_val_csp)

        # Convert to 2-class logits
        logits_val = np.column_stack([-logits_val, logits_val])

        # Fit temperature scaler
        logits_t = torch.tensor(logits_val, dtype = torch.float32)
        labels_t = torch.tensor(y_val, dtype = torch.long)
        self.scaler = TemperatureScaler().to("cpu")
        self.scaler.fit(logits_t, labels_t)

    # Predict probabilities for given data
    def predict_proba(self, epoch_data, return_unscaled = False):
        X = self._normalize(epoch_data)
        X = X[np.newaxis, :, :]

        # CSP Transform
        X_csp = self.csp.transform(X)

        # LDA Logits
        logits = self.lda.decision_function(X_csp)
        logits = np.column_stack([-logits, logits])

        # Apply Temperature Scaling
        logits_t = torch.tensor(logits, dtype = torch.float32)
        unscaled_logits_t = logits_t.clone()
        if self.scaler is not None:
            logits_t = self.scaler(logits_t)

        # Softmax
        probs = torch.softmax(logits_t, dim = 1)
        unscaled_probs = torch.softmax(unscaled_logits_t, dim = 1)

        if return_unscaled:
            return float(probs[0, 1].item()), float(unscaled_probs[0, 1].item())
        return float(probs[0, 1].item())

    # Save the model and scaler
    def save(self, path):
        torch.save({
            "csp": self.csp,
            "lda": self.lda,
            "temperature": self.scaler.state_dict(),
            "n_components": self.n_components,
        }, path)

    # Load a saved model and scaler
    @staticmethod
    def load(path):
        import torch.serialization
        from mne.decoding import CSP

        torch.serialization.add_safe_globals([CSP])

        checkpoint = torch.load(path, map_location=torch.device("cpu"), weights_only=False)

        model = CSP_LDA_Model()

        model.csp = checkpoint["csp"]
        model.lda = checkpoint["lda"]
        model.n_components = checkpoint["n_components"]

        scaler = TemperatureScaler().to("cpu")

        if checkpoint["temperature"] is not None:
            scaler.load_state_dict(checkpoint["temperature"])

        model.scaler = scaler

        return model
