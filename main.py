import yaml

# Load YAML parameters
with open("parameters.yaml", "r") as file:
    params = yaml.safe_load(file)



# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=params['test_size'],
    random_state=params['random_state']
)

# Create model
model = Sequential([
    Dense(params['hidden_layer_1'], activation='relu', input_shape=(4,)),
    Dense(params['hidden_layer_2'], activation='relu'),
    Dense(params['num_classes'], activation='softmax')
])

# Compile
model.compile(
    optimizer=Adam(learning_rate=params['learning_rate']),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(
    X_train, y_train,
    epochs=params['epochs'],
    batch_size=params['batch_size'],
    validation_split=0.2
)