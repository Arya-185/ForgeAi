# agent.py
import os
import pickle
import random
from collections import deque

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

from config import (ACTION_SIZE, DISCOUNT, EPSILON_DECAY, EPSILON_END,
                    EPSILON_START, LEARNING_RATE, MIN_REPLAY_MEMORY_SIZE,
                    MINIBATCH_SIZE, PER_ALPHA, PER_BETA, PER_EPSILON,
                    REPLAY_MEMORY_SIZE, STATE_SHAPE, VECTOR_STATE_SHAPE)


class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=PER_ALPHA):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0

    def add(self, experience):
        self.buffer.append(experience)
        self.priorities.append(self.max_priority)

    def sample(self, beta=PER_BETA):
        priorities = np.array(self.priorities, dtype=np.float64)
        probs = priorities ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(len(self.buffer), MINIBATCH_SIZE, p=probs)
        experiences = [self.buffer[i] for i in indices]

        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = np.array(weights, dtype=np.float32)

        return experiences, indices, weights

    def update_priorities(self, indices, errors):
        for i, error in zip(indices, errors):
            priority = (abs(error) + PER_EPSILON) ** self.alpha
            self.priorities[i] = priority
            self.max_priority = max(self.max_priority, priority)

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, model_name):
        self.model_name = model_name
        self.replay_memory = PrioritizedReplayBuffer(REPLAY_MEMORY_SIZE)
        self.epsilon = EPSILON_START
        self.beta = PER_BETA
        self.model = self._create_dueling_dqn_model()
        self.target_model = self._create_dueling_dqn_model()
        self.target_model.set_weights(self.model.get_weights())

    def save_state(self, model_path, replay_path):
        self.model.save_weights(model_path)
        with open(replay_path, 'wb') as f:
            pickle.dump({'replay_memory': self.replay_memory, 'epsilon': self.epsilon}, f)
        print("Agent state saved.")

    def load_state(self, model_path, replay_path):
        if os.path.exists(model_path):
            print(f"Loading model weights from: {model_path}")
            self.model.load_weights(model_path)
            self.target_model.set_weights(self.model.get_weights())
        if os.path.exists(replay_path):
            with open(replay_path, 'rb') as f:
                data = pickle.load(f)
                self.replay_memory = data['replay_memory']
                self.epsilon = data['epsilon']
            print(f"Replay memory loaded. Size: {len(self.replay_memory)}")

    def _create_dueling_dqn_model(self):
        image_input = layers.Input(shape=STATE_SHAPE, name='image_input')
        cnn = layers.Conv2D(32, (8, 8), strides=4, activation='relu')(image_input)
        cnn = layers.Conv2D(64, (4, 4), strides=2, activation='relu')(cnn)
        cnn = layers.Conv2D(64, (3, 3), strides=1, activation='relu')(cnn)
        cnn_flattened = layers.Flatten()(cnn)

        vector_input = layers.Input(shape=VECTOR_STATE_SHAPE, name='vector_input')
        dense = layers.Dense(16, activation='relu')(vector_input)

        combined = layers.Concatenate()([cnn_flattened, dense])

        # Dueling DQN Architecture
        value_stream = layers.Dense(512, activation='relu')(combined)
        value = layers.Dense(1, activation='linear')(value_stream)

        advantage_stream = layers.Dense(512, activation='relu')(combined)
        advantage = layers.Dense(ACTION_SIZE, activation='linear')(advantage_stream)

        # Combine value and advantage streams
        output = value + (advantage - tf.reduce_mean(advantage, axis=1, keepdims=True))

        model = Model(inputs=[image_input, vector_input], outputs=output)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss='huber')
        return model

    def update_replay_memory(self, experience):
        self.replay_memory.add(experience)

    def get_action(self, state):
        if random.random() > self.epsilon:
            image_state, vector_state = state
            q_values = self.model.predict({
                'image_input': np.expand_dims(image_state, axis=0),
                'vector_input': np.expand_dims(vector_state, axis=0)
            }, verbose=0)
            return np.argmax(q_values[0])
        return random.randrange(ACTION_SIZE)

    def train(self):
        if len(self.replay_memory) < MIN_REPLAY_MEMORY_SIZE:
            return

        experiences, indices, weights = self.replay_memory.sample(self.beta)

        current_states_img = np.array([exp[0][0] for exp in experiences])
        current_states_vec = np.array([exp[0][1] for exp in experiences])

        next_states_img = np.array([exp[3][0] for exp in experiences])
        next_states_vec = np.array([exp[3][1] for exp in experiences])

        current_q_values = self.model.predict({
            'image_input': current_states_img, 'vector_input': current_states_vec
        }, verbose=0, batch_size=MINIBATCH_SIZE)

        # Double DQN: Use main model to select best action, target model to evaluate
        next_actions = np.argmax(self.model.predict({
            'image_input': next_states_img, 'vector_input': next_states_vec
        }, verbose=0, batch_size=MINIBATCH_SIZE), axis=1)

        future_q_values = self.target_model.predict({
            'image_input': next_states_img, 'vector_input': next_states_vec
        }, verbose=0, batch_size=MINIBATCH_SIZE)

        target_q_values = np.copy(current_q_values)
        td_errors = []

        for i, (state, action, reward, next_state, done) in enumerate(experiences):
            if not done:
                q_future = future_q_values[i][next_actions[i]]
                new_q = reward + DISCOUNT * q_future
            else:
                new_q = reward

            old_q = current_q_values[i][action]
            target_q_values[i][action] = new_q
            td_errors.append(abs(old_q - new_q))

        self.model.fit(
            {'image_input': current_states_img, 'vector_input': current_states_vec},
            target_q_values,
            batch_size=MINIBATCH_SIZE,
            verbose=0,
            shuffle=False,
            sample_weight=weights
        )

        self.replay_memory.update_priorities(indices, td_errors)

        if self.epsilon > EPSILON_END:
            self.epsilon *= EPSILON_DECAY

        self.beta = min(1.0, self.beta + 0.001)

    def update_target_model(self):
        self.target_model.set_weights(self.model.get_weights())
