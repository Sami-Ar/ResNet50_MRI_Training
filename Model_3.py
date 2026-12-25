import numpy as np 
import pandas as pd 
import keras
from keras.models import Sequential
from keras.layers import Conv2D,Flatten,Dense, GlobalAveragePooling2D,MaxPooling2D,BatchNormalization,ReLU,Add
from keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import(accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
# Loading the variables

data = np.load('/kaggle/input/datasets/sami228/mri-data-processed-npz/MRI-Data-processed.npz')
x = data['x'][..., np.newaxis]   # (3064, 128, 128, 1)
y = data['y'] - 1                # 1-3 becomes 0-2
pid = data['pid']

def split(idx, size):
    gss = GroupShuffleSplit(n_splits=1, test_size=size, random_state=42)
    a, b = next(gss.split(idx, groups=pid[idx]))
    return idx[a], idx[b]

train_idx, test_idx = split(np.arange(len(y)), 0.2)
train_idx, val_idx = split(train_idx, 0.1)

X_tr, y_tr = x[train_idx], y[train_idx]
X_val, y_val = x[val_idx], y[val_idx]
X_test, y_test = x[test_idx], y[test_idx]

for name, i in [('train', train_idx), ('val', val_idx), ('test', test_idx)]:
    print(name, len(i), 'images,', len(set(pid[i])), 'patients, classes:', np.bincount(y[i], minlength=3))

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
keras.utils.set_random_seed(0)   

# layer 1 (inputs)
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

# For outputs
x = GlobalAveragePooling2D()(x) 
outputs = Dense(3, activation='softmax')(x)
model = keras.Model(inputs, outputs)


# Compiling the model
model.compile(loss= 'sparse_categorical_crossentropy', optimizer='Adam', metrics = ['accuracy'])

#model.summary()
#saving the model if it stops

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
# Save the history 
with open('history.pkl', 'wb') as f:
    pickle.dump(history.history, f)

# Saving the model
model.save('my_model.keras')

# Predict on the test set
y_prob = model.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)

#setting label names

labels = [0, 1, 2]
class_names = ['Meningioma', 'Glioma', 'Pituitary']   

#printing the results
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))
print("F1-score :", f1_score(y_test, y_pred, average='macro', labels=labels, zero_division=0))

print(classification_report(y_test, y_pred, labels=labels, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=labels)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap='Blues')
plt.show()
