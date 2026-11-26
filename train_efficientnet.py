
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pandas as pd
import tensorflow as tf

# Proje klasörü
BASE_DIR = (
    "/mnt/c/Users/iremnur/Downloads/"
    "Dataset from fundus images for the study of diabetic retinopathy_V03"
)

IMG_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 1
SEED = 42

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)


def make_dataset(csv_name, training=False):
    csv_path = os.path.join(BASE_DIR, csv_name)
    df = pd.read_csv(csv_path)

    paths = [
        os.path.join(BASE_DIR, path)
        for path in df["image_path"]
    ]
    labels = df["label_id"].astype("int32").values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            len(df),
            seed=SEED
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

    return dataset


def main():
    print("Veri kümeleri hazırlanıyor...")

    train_ds = make_dataset(
        "train.csv",
        training=True
    )
    val_ds = make_dataset("validation.csv")

    print("EfficientNetB0 modeli kuruluyor...")

    base_model = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False

    inputs = tf.keras.Input(
        shape=(224, 224, 3)
    )

    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    outputs = tf.keras.layers.Dense(
        3,
        activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Eğitim başlıyor...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    model_path = os.path.join(
        BASE_DIR,
        "efficientnetb0_first_experiment.keras"
    )

    model.save(model_path)

    metrics = pd.DataFrame([{
        "train_loss": history.history["loss"][-1],
        "train_accuracy": history.history["accuracy"][-1],
        "validation_loss": history.history["val_loss"][-1],
        "validation_accuracy": history.history["val_accuracy"][-1]
    }])

    metrics_path = os.path.join(
        BASE_DIR,
        "efficientnetb0_training_metrics.csv"
    )

    metrics.to_csv(metrics_path, index=False)

    print("\nİLK DENEY TAMAMLANDI")
    print(metrics.to_string(index=False))
    print("Model kaydedildi:", model_path)
    print("Metrikler kaydedildi:", metrics_path)


if __name__ == "__main__":
    main()

