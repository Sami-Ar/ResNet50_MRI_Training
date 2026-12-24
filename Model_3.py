import numpy as np 
import pandas as pd 
import keras
from keras.models import Sequential
from sklearn.utils.class_weight import compute_class_weight
from keras.layers import Conv2D,Flatten,Dense, GlobalAveragePooling2D,MaxPooling2D,BatchNormalization,ReLU,Add
from keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import(accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

# Load the variables
data = np.load('Brain_Tumor_Preprocessed.npz')
X_train = data['X_train']
y_train = data['y_train'] - 1
X_test = data['X_test']
y_test = data['y_test'] - 1


def block(x, filters, stride=1, project=False):
    shortcut = x
    if project:  
        shortcut = Conv2D(filters * 4, 1, strides=stride)(shortcut)
        shortcut = BatchNormalization()(shortcut)

    x = Conv2D(filters, 1, strides=stride)(x)  
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = Conv2D(filters, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = Conv2D(filters * 4, 1)(x)
    x = BatchNormalization()(x)

    x = Add()([x, shortcut])
    return ReLU()(x) 
backup = keras.callbacks.BackupAndRestore(backup_dir='backup_augmented')   
keras.utils.set_random_seed(0) # then 1, then 2 for the other runs


# layer 1
inputs = keras.Input(shape=(128, 128, 1))
x = Conv2D(64, 7, strides=2, padding='same')(inputs)   
x = BatchNormalization()(x)
x = ReLU()(x)
x = MaxPooling2D(3, strides=2, padding='same')(x) 

# layer 2
x = block(x, 64, stride=1, project=True)

# layer 3
x = block(x, 64, stride=1, project=False)

# layer 4
x = block(x, 64, stride=1, project=False)

# layer 5
x = block(x, 128, stride=2, project=True)

# layer 6
x = block(x, 128, stride=1, project=False)

# layer 7
x = block(x, 128, stride=1, project=False)
    
# layer 8
x = block(x, 128, stride=1, project=False)

# layer 9
x = block(x, 256, stride=2, project=True)

# layer 10
x = block(x, 256, stride=1, project=False)

# layer 11
x = block(x, 256, stride=1, project=False)

# layer 12
x = block(x, 256, stride=1, project=False)

# layer 13
x = block(x, 256, stride=1, project=False)

# layer 14
x = block(x, 256, stride=1, project=False)

# layer 15
x = block(x, 512, stride=2, project=True)

# layer 16
x = block(x, 512, stride=1, project=False)

# layer 17
x = block(x, 512, stride=1, project=False)

# For classification 
x = GlobalAveragePooling2D()(x) 
outputs = Dense(3, activation='softmax')(x)
model = keras.Model(inputs, outputs)


# Compiling the model
model.compile(loss= 'sparse_categorical_crossentropy', optimizer='Adam', metrics = ['accuracy'])

#model.summary()
checkpoint = ModelCheckpoint(
    'best_model.keras',        
    monitor='val_loss',       
    save_best_only=True,       # only overwrite when it improves
    verbose=1                  # prints a message when it saves
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,                # stop after 8 epochs with no improvement
    restore_best_weights=True  # put the best weights back in the model at the end
)

# Training the model
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.1, stratify=y_train, random_state=42
)

if X_tr.ndim == 3:                      
    X_tr = X_tr[..., np.newaxis]
X_tr = X_tr.astype('float32')

augment = keras.Sequential([
    keras.layers.RandomRotation(0.05, fill_mode='constant'),
    keras.layers.RandomTranslation(0.05, 0.05, fill_mode='constant'),
    keras.layers.RandomZoom(0.1, fill_mode='constant'),
])

rng = np.random.default_rng(0)
target = np.bincount(y_tr).max()        
new_X, new_y = [X_tr], [y_tr]

for label in np.unique(y_tr):
    idx = np.where(y_tr == label)[0]
    needed = target - len(idx)
    if needed > 0:
        picks = rng.choice(idx, size=needed)     # images to copy
        copies = augment(X_tr[picks], training=True)
        new_X.append(keras.ops.convert_to_numpy(copies))
        new_y.append(y_tr[picks])

X_tr = np.concatenate(new_X)
y_tr = np.concatenate(new_y)
print(np.bincount(y_tr))                

history = model.fit(X_tr, y_tr, epochs=20,
                    validation_data=(X_val, y_val),
                    callbacks=[checkpoint, early_stop, backup])
# Save the history variable
with open('history.pkl', 'wb') as f:
    pickle.dump(history.history, f)

# Saving the model
model.save('my_model.keras')

# Predict on the test set
y_prob = model.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)

labels = [0, 1, 2]
class_names = ['Meningioma', 'Glioma', 'Pituitary']   

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))
print("F1-score :", f1_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))

print(classification_report(y_test, y_pred, labels=labels, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=labels)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap='Blues')
plt.show()