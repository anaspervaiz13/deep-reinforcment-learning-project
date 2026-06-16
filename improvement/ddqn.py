import json

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


BATCH_SIZE = 32
LR = 0.01
GAMMA = 0.9
TARGET_REPLACE_ITER = 100
MEMORY_CAPACITY = 2000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checkpoint_load_kwargs():
    return {
        "map_location": torch.device("cpu"),
        "weights_only": False,
    }


def double_q_bootstrap(q_eval_next, q_target_next):
    best_actions = q_eval_next.argmax(dim=1, keepdim=True)
    return q_target_next.gather(1, best_actions)


class Net(nn.Module):
    def __init__(self, n_states, n_actions):
        super().__init__()
        self.fc1 = nn.Linear(n_states, 8)
        self.fc1.weight.data.normal_(0, 0.1)
        self.fc2 = nn.Linear(8, 8)
        self.fc2.weight.data.normal_(0, 0.1)
        self.out = nn.Linear(8, n_actions)
        self.out.weight.data.normal_(0, 0.1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class DQN(object):
    def __init__(self, n_states, n_actions):
        self.n_states = n_states
        self.n_actions = n_actions
        self.eval_net = Net(n_states, n_actions).to(device)
        self.target_net = Net(n_states, n_actions).to(device)
        self.learn_step_counter = 0
        self.memory_counter = 0
        self.memory = np.zeros((MEMORY_CAPACITY, self.n_states * 2 + 2))
        self.optimizer = torch.optim.Adam(self.eval_net.parameters(), lr=LR)
        self.loss_func = nn.MSELoss().to(device)

    def choose_action(self, x, epsilon):
        x = torch.FloatTensor(x).to(device)
        x = torch.unsqueeze(x, 0)
        if np.random.uniform() > epsilon:
            actions_value = self.eval_net.forward(x)
            action = torch.max(actions_value, 1)[1].data.detach().cpu().numpy()
            action = action if isinstance(action, int) else action[0]
        else:
            action = np.random.randint(0, self.n_actions)
            action = action if isinstance(action, int) else action[0]
        return action

    def store_transition(self, s, a, r, s_):
        transition = np.hstack((s, [a, r], s_))
        index = self.memory_counter % MEMORY_CAPACITY
        self.memory[index, :] = transition
        self.memory_counter += 1

    def learn(self):
        if self.learn_step_counter % TARGET_REPLACE_ITER == 0:
            self.target_net.load_state_dict(self.eval_net.state_dict())
        self.learn_step_counter += 1

        sample_index = np.random.choice(MEMORY_CAPACITY, BATCH_SIZE)
        b_memory = self.memory[sample_index, :]
        b_s = torch.FloatTensor(b_memory[:, :self.n_states]).to(device)
        b_a = torch.LongTensor(b_memory[:, self.n_states:self.n_states + 1].astype(int)).to(device)
        b_r = torch.FloatTensor(b_memory[:, self.n_states + 1:self.n_states + 2]).to(device)
        b_s_ = torch.FloatTensor(b_memory[:, -self.n_states:]).to(device)

        q_eval = self.eval_net(b_s).gather(1, b_a)
        q_eval_next = self.eval_net(b_s_).detach()
        q_target_next = self.target_net(b_s_).detach()
        q_next = double_q_bootstrap(q_eval_next, q_target_next)
        q_target = b_r + GAMMA * q_next
        loss = self.loss_func(q_eval, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def save(self, path):
        torch.save(self.eval_net, path + '/eval_net.pt')
        torch.save(self.target_net, path + '/target_net.pt')
        d = {
            'n_states': self.n_states,
            'n_actions': self.n_actions,
            'learn_step_counter': self.learn_step_counter,
            'memory_counter': self.memory_counter,
            'memory': self.memory.tolist()
        }
        with open(path + "/params.json", "w") as outfile:
            json.dump(d, outfile)

    def load(self, path):
        with open(path + "/params.json", "r") as openfile:
            d = json.load(openfile)

        self.n_states = d['n_states']
        self.n_actions = d['n_actions']
        self.learn_step_counter = d['learn_step_counter']
        self.memory_counter = d['memory_counter']
        self.memory = np.array(d['memory'])

        self.eval_net = torch.load(path + '/eval_net.pt', **checkpoint_load_kwargs()).to(device)
        self.target_net = torch.load(path + '/target_net.pt', **checkpoint_load_kwargs()).to(device)
        self.eval_net.eval()
        self.target_net.eval()
