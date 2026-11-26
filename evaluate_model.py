
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = (
    "/mnt/c/Users/iremnur/Downloads/"
    "Dataset from fundus images for the study of diabetic retinopathy_V03"
)

MODEL_NAME = "efficientnetb0_first_experiment.keras"
TEST_CSV = "test.csv"
BATCH_SIZE = 4
IMG_SIZE = 224

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)


def make_test_dataset():
    df = pd.read_csv(
        os.path.join(BASE_DIR, TEST_CSV)
    )

    paths = [
        os.path.join(BASE_DIR, path)
        for path in df["image_path"]
    ]

    labels = df["label_id"].astype("int32").values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_jpeg(
            image,
            channels=3
        )
        image = tf.image.resize(
            image,
            (IMG_SIZE, IMG_SIZE)
        )
        image = tf.cast(image, tf.float32)
        return image, label

    dataset = dataset.map(
        load_image,
        num_parallel_calls=2
    )
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(1)

    return df, dataset


def main():
    print("Test verisi yükleniyor...")
    df, test_ds = make_test_dataset()

    y_true = df["label_id"].astype("int32").values

    model_path = os.path.join(
        BASE_DIR,
        MODEL_NAME
    )

    print("Model yükleniyor...")
    model = tf.keras.models.load_model(model_path)

    print("Tahminler yapılıyor...")
    probabilities = model.predict(
        test_ds,
        verbose=1
    )

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

    print("\n--- TEST SONUÇLARI ---")
    print("Test örnek sayısı:", len(y_true))
    print("Accuracy:", round(
        accuracy_score(y_true, y_pred), 4
    ))
    print("Macro Precision:", round(
        precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ), 4
    ))
    print("Macro Recall:", round(
        recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ), 4
    ))
    print("Macro F1:", round(
        f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ), 4
    ))

    print("\n--- SINIF BAZLI RAPOR ---")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=[
            "Healthy",
            "NPDR",
            "PDR"
        ],
        zero_division=0
    ))

    print("--- CONFUSION MATRIX ---")
    print(confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    ))

    results = df.copy()
    results["true_label"] = y_true
    results["predicted_label"] = y_pred
    results["prob_healthy"] = probabilities[:, 0]
    results["prob_npdr"] = probabilities[:, 1]
    results["prob_pdr"] = probabilities[:, 2]
    results["correct"] = y_true == y_pred

    output_path = os.path.join(
        BASE_DIR,
        "efficientnetb0_test_predictions.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("\nTahminler kaydedildi:", output_path)


if __name__ == "__main__":
    main()

