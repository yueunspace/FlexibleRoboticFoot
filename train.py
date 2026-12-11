import tensorflow as tf
from tensorflow.keras import layers

DATA_DIR = "data"
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS_HEAD = 8
EPOCHS_FINE = 5
MODEL_NAME = "mobilenetv2" 

train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="categorical",
    shuffle=True
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/val",
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="categorical",
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)


augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),      
    layers.RandomContrast(0.1),
])

if MODEL_NAME.lower() == "mobilenetv2":
    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet"
    )
    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
elif MODEL_NAME.lower() == "efficientnetb0":
    base = tf.keras.applications.EfficientNetB0(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet"
    )
    preprocess = tf.keras.applications.efficientnet.preprocess_input
else:
    raise ValueError("MODEL_NAME must be 'mobilenetv2' or 'efficientnetb0'")

base.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = augment(inputs)
x = preprocess(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("steepness_best.keras", save_best_only=True)
]

print("\n=== Training head ===")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=callbacks)

base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n=== Fine-tuning ===")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=callbacks)

model.save("steepness_classifier.keras")
print("Saved: steepness_classifier.keras")
print("Saved best: steepness_best.keras")
