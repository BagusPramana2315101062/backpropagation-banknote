# src/backpropagation.py

"""
Implementasi Artificial Neural Network 4-2-1 menggunakan algoritma Backpropagation.

Arsitektur:
4 input neuron  -> 2 hidden neuron -> 1 output neuron

Fungsi aktivasi:
Sigmoid

Learning:
Stochastic Gradient Descent, yaitu update bobot dilakukan setiap 1 data latih.

Fungsi error:
Mean Squared Error atau MSE
"""

import numpy as np


class BackpropagationANN:
    def __init__(
        self,
        input_neurons=4,
        hidden_neurons=2,
        output_neurons=1,
        learning_rate=0.5,
        random_state=42
    ):
        self.input_neurons = input_neurons
        self.hidden_neurons = hidden_neurons
        self.output_neurons = output_neurons
        self.learning_rate = learning_rate
        self.random_state = random_state

        self._initialize_weights()

    def _initialize_weights(self):
        """
        Inisialisasi bobot awal.
        Nilai bobot dibuat kecil agar proses training lebih stabil.
        """
        np.random.seed(self.random_state)

        self.v = np.random.uniform(
            low=-0.5,
            high=0.5,
            size=(self.input_neurons, self.hidden_neurons)
        )

        self.v_bias = np.random.uniform(
            low=-0.5,
            high=0.5,
            size=(1, self.hidden_neurons)
        )

        self.w = np.random.uniform(
            low=-0.5,
            high=0.5,
            size=(self.hidden_neurons, self.output_neurons)
        )

        self.w_bias = np.random.uniform(
            low=-0.5,
            high=0.5,
            size=(1, self.output_neurons)
        )

    @staticmethod
    def sigmoid(x):
        """
        Fungsi aktivasi sigmoid.
        Output berada pada rentang 0 sampai 1.
        """
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def sigmoid_derivative(output):
        """
        Turunan sigmoid.
        Parameter output adalah hasil sigmoid, bukan nilai input mentah.
        """
        return output * (1 - output)

    def forward(self, X):
        """
        Forward propagation.

        Parameter:
        X : array input dengan shape (jumlah_data, 4)

        Return:
        z_in : input bersih ke hidden layer
        z    : output hidden layer setelah sigmoid
        y_in : input bersih ke output layer
        y    : output akhir setelah sigmoid
        """
        z_in = np.dot(X, self.v) + self.v_bias
        z = self.sigmoid(z_in)

        y_in = np.dot(z, self.w) + self.w_bias
        y = self.sigmoid(y_in)

        return z_in, z, y_in, y

    @staticmethod
    def mean_squared_error(y_true, y_pred):
        """
        Menghitung Mean Squared Error.
        """
        y_true = y_true.reshape(-1, 1)
        y_pred = y_pred.reshape(-1, 1)
        return np.mean((y_true - y_pred) ** 2)

    def train_one_sample(self, x, target):
        """
        Melatih model untuk satu data.
        Bagian ini menunjukkan proses inti backpropagation:
        forward -> hitung error -> backward -> update bobot.
        """
        x = x.reshape(1, -1)
        target = np.array([[target]])

        # =========================
        # 1. Forward propagation
        # =========================
        z_in, z, y_in, y = self.forward(x)

        # =========================
        # 2. Hitung error
        # =========================
        error = target - y

        # Delta output:
        # delta = (t - y) * y * (1 - y)
        delta_output = error * self.sigmoid_derivative(y)

        # Simpan bobot lama hidden-output.
        # Bobot lama dipakai untuk menghitung delta hidden.
        w_old = self.w.copy()

        # =========================
        # 3. Update bobot hidden ke output
        # =========================
        delta_w = self.learning_rate * np.dot(z.T, delta_output)
        delta_w_bias = self.learning_rate * delta_output

        self.w += delta_w
        self.w_bias += delta_w_bias

        # =========================
        # 4. Backward ke hidden layer
        # =========================
        delta_hidden = np.dot(delta_output, w_old.T) * self.sigmoid_derivative(z)

        # =========================
        # 5. Update bobot input ke hidden
        # =========================
        delta_v = self.learning_rate * np.dot(x.T, delta_hidden)
        delta_v_bias = self.learning_rate * delta_hidden

        self.v += delta_v
        self.v_bias += delta_v_bias

        # Error per data memakai 1/2(t-y)^2 agar sesuai materi manual
        sample_error = 0.5 * (target - y) ** 2

        step_info = {
            "x": x,
            "target": target,
            "z_in": z_in,
            "z": z,
            "y_in": y_in,
            "y": y,
            "error": error,
            "sample_error": sample_error,
            "delta_output": delta_output,
            "delta_w": delta_w,
            "delta_w_bias": delta_w_bias,
            "delta_hidden": delta_hidden,
            "delta_v": delta_v,
            "delta_v_bias": delta_v_bias
        }

        return step_info

    def train(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        max_epoch=1000,
        target_error=0.001,
        patience=30,
        min_delta=0.00001,
        verbose=True
    ):
        """
        Training model dengan early stopping.

        Training berhenti jika:
        1. MSE training <= target_error, atau
        2. validation MSE tidak membaik selama patience epoch, atau
        3. epoch mencapai max_epoch.
        """
        X_train = np.array(X_train, dtype=float)
        y_train = np.array(y_train, dtype=float).reshape(-1)

        if X_val is not None and y_val is not None:
            X_val = np.array(X_val, dtype=float)
            y_val = np.array(y_val, dtype=float).reshape(-1)

        history = []

        best_monitor_loss = np.inf
        best_weights = None
        patience_counter = 0
        stopped_reason = "Mencapai maksimum epoch"

        for epoch in range(1, max_epoch + 1):
            # Acak urutan data setiap epoch
            indices = np.arange(X_train.shape[0])
            np.random.shuffle(indices)

            for idx in indices:
                self.train_one_sample(X_train[idx], y_train[idx])

            # Evaluasi training pada akhir epoch
            _, _, _, y_train_pred = self.forward(X_train)
            train_mse = self.mean_squared_error(y_train, y_train_pred)
            train_acc = self.accuracy(X_train, y_train)

            if X_val is not None and y_val is not None:
                _, _, _, y_val_pred = self.forward(X_val)
                val_mse = self.mean_squared_error(y_val, y_val_pred)
                val_acc = self.accuracy(X_val, y_val)
                monitor_loss = val_mse
            else:
                val_mse = np.nan
                val_acc = np.nan
                monitor_loss = train_mse

            history.append({
                "epoch": epoch,
                "train_mse": train_mse,
                "train_accuracy": train_acc,
                "val_mse": val_mse,
                "val_accuracy": val_acc
            })

            if verbose and (epoch == 1 or epoch % 10 == 0):
                if X_val is not None:
                    print(
                        f"Epoch {epoch:4d} | "
                        f"MSE Train: {train_mse:.6f} | "
                        f"Akurasi Train: {train_acc:.4f} | "
                        f"MSE Val: {val_mse:.6f} | "
                        f"Akurasi Val: {val_acc:.4f}"
                    )
                else:
                    print(
                        f"Epoch {epoch:4d} | "
                        f"MSE Train: {train_mse:.6f} | "
                        f"Akurasi Train: {train_acc:.4f}"
                    )

            # Syarat berhenti berdasarkan target error
            if train_mse <= target_error:
                stopped_reason = f"Target error tercapai: train MSE <= {target_error}"
                best_weights = self.get_weights()
                break

            # Early stopping berdasarkan monitor loss
            improvement = best_monitor_loss - monitor_loss

            if improvement > min_delta:
                best_monitor_loss = monitor_loss
                best_weights = self.get_weights()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                stopped_reason = (
                    f"Early stopping aktif: tidak ada perbaikan lebih dari "
                    f"{min_delta} selama {patience} epoch"
                )
                break

        if best_weights is not None:
            self.set_weights(best_weights)

        training_info = {
            "history": history,
            "stopped_epoch": history[-1]["epoch"],
            "stopped_reason": stopped_reason,
            "best_monitor_loss": best_monitor_loss
        }

        return training_info

    def predict_proba(self, X):
        """
        Menghasilkan probabilitas output.
        """
        X = np.array(X, dtype=float)
        _, _, _, y = self.forward(X)
        return y.reshape(-1)

    def predict(self, X, threshold=0.5):
        """
        Menghasilkan kelas prediksi 0 atau 1.
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

    def accuracy(self, X, y_true, threshold=0.5):
        """
        Menghitung akurasi.
        """
        y_true = np.array(y_true).reshape(-1)
        y_pred = self.predict(X, threshold=threshold)
        return np.mean(y_true == y_pred)

    def get_weights(self):
        """
        Mengambil semua bobot model.
        """
        return {
            "v": self.v.copy(),
            "v_bias": self.v_bias.copy(),
            "w": self.w.copy(),
            "w_bias": self.w_bias.copy()
        }

    def set_weights(self, weights):
        """
        Mengatur bobot model dari dictionary.
        """
        self.v = weights["v"].copy()
        self.v_bias = weights["v_bias"].copy()
        self.w = weights["w"].copy()
        self.w_bias = weights["w_bias"].copy()

    def print_weights(self):
        """
        Menampilkan bobot model.
        """
        print("\n=== BOBOT INPUT KE HIDDEN (v) ===")
        print(self.v)

        print("\n=== BIAS HIDDEN (v_bias) ===")
        print(self.v_bias)

        print("\n=== BOBOT HIDDEN KE OUTPUT (w) ===")
        print(self.w)

        print("\n=== BIAS OUTPUT (w_bias) ===")
        print(self.w_bias)


def manual_demo_weights():
    """
    Bobot awal manual sesuai rancangan laporan.
    Dipakai untuk menjelaskan 2 data contoh secara hitungan manual.
    """
    weights = {
        "v": np.array([
            [0.15, 0.25],
            [0.20, 0.30],
            [0.25, 0.35],
            [0.30, 0.40]
        ], dtype=float),

        "v_bias": np.array([[0.10, 0.20]], dtype=float),

        "w": np.array([
            [0.40],
            [0.45]
        ], dtype=float),

        "w_bias": np.array([[0.35]], dtype=float)
    }

    return weights