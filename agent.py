# agent.py
import os
import pickle
import random
from collections import deque

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers

from config import (
    ACTION_SIZE, DISCOUNT, EPSILON_DECAY, EPSILON_END,
    EPSILON_START, LEARNING_RATE, MIN_REPLAY_MEMORY_SIZE,
    MINIBATCH_SIZE, REPLAY_MEMORY_SIZE, STATE_SHAPE
)

# Ensure NPU/GPU is used if available
try:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        # Check for NPU or other accelerators explicitly if needed
        # Often NPUs are exposed as generic accelerators or XLA devices
        pass
except Exception as e:
    print(f"Hardware configuration error: {e}")

class DRQNAgent:
    def __init__(self, model_name):
        self.model_name = model_name
        self.replay_memory = deque(maxlen=REPLAY_MEMORY_SIZE)
        self.epsilon = EPSILON_START
        self.model = self._create_drqn_model()
        self.target_model = self._create_drqn_model()
        self.target_model.set_weights(self.model.get_weights())

    def _create_drqn_model(self):
        # Input shape: (Sequence_Length, Height, Width, Channels)
        input_layer = layers.Input(shape=STATE_SHAPE)

        # TimeDistributed CNN to process each frame in the sequence
        # Standard DQN feature extractor applied to each time step
        x = layers.TimeDistributed(layers.Conv2D(32, (8, 8), strides=4, activation='relu'))(input_layer)
        x = layers.TimeDistributed(layers.Conv2D(64, (4, 4), strides=2, activation='relu'))(x)
        x = layers.TimeDistributed(layers.Conv2D(64, (3, 3), strides=1, activation='relu'))(x)
        x = layers.TimeDistributed(layers.Flatten())(x)

        # LSTM Layer for temporal dependencies
        x = layers.LSTM(512, activation='tanh')(x)

        # Output Layer
        output = layers.Dense(ACTION_SIZE, activation='linear')(x)

        model = Model(inputs=input_layer, outputs=output)
        model.compile(optimizer=optimizers.Adam(learning_rate=LEARNING_RATE), loss='mse')
        return model

    def update_replay_memory(self, experience):
        # experience: (state, action, reward, next_state, done)
        self.replay_memory.append(experience)

    def get_action(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(ACTION_SIZE)

        # State shape is (Sequence, H, W, C), need to add Batch dim -> (1, Seq, H, W, C)
        state_tensor = np.expand_dims(state, axis=0)
        q_values = self.model.predict(state_tensor, verbose=0)
        return np.argmax(q_values[0])

    def train(self):
        if len(self.replay_memory) < MIN_REPLAY_MEMORY_SIZE:
            return

        minibatch = random.sample(self.replay_memory, MINIBATCH_SIZE)

        states = np.array([i[0] for i in minibatch])
        actions = np.array([i[1] for i in minibatch])
        rewards = np.array([i[2] for i in minibatch])
        next_states = np.array([i[3] for i in minibatch])
        dones = np.array([i[4] for i in minibatch])

        # Predict Q-values for current states
        current_qs = self.model.predict(states, verbose=0)

        # Predict Q-values for next states using Target Model
        future_qs = self.target_model.predict(next_states, verbose=0)

        X = []
        Y = []

        for index, (action, reward, done) in enumerate(zip(actions, rewards, dones)):
            current_q = current_qs[index]

            if done:
                new_q = reward
            else:
                new_q = reward + DISCOUNT * np.amax(future_qs[index])

            current_q[action] = new_q

            X.append(states[index])
            Y.append(current_q)

        self.model.fit(np.array(X), np.array(Y), batch_size=MINIBATCH_SIZE, verbose=0, shuffle=False)

        if self.epsilon > EPSILON_END:
            self.epsilon *= EPSILON_DECAY

    def update_target_model(self):
        self.target_model.set_weights(self.model.get_weights())

    def save_model(self):
        self.model.save(f"{self.model_name}.keras")

    def load_model(self):
        if os.path.exists(f"{self.model_name}.keras"):
            self.model = tf.keras.models.load_model(f"{self.model_name}.keras")
            self.target_model.set_weights(self.model.get_weights())
            print("Model loaded.")
