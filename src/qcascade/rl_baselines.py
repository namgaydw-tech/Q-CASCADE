"""Action-feature DQN and clipped PPO for the existing finite rewrite MDP."""

from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from qcascade.policy import lower_cvar, make_policy, tail_utility


def train_baseline(method, env, circuits, scenarios, evaluator, *, seed, rounds, episodes, alpha, thresholds):
    """Each terminal simulation supplies one return and no per-step quantum rewards."""
    if method not in {"dqn", "ppo"} or len(thresholds) != len(scenarios):
        raise ValueError("expected DQN/PPO and one pre-calibrated threshold per scenario")
    rng = np.random.default_rng(seed)
    actor = make_policy(seed)
    critic = deepcopy(actor)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.003)
    value_optimizer = torch.optim.Adam(critic.parameters(), lr=.003)
    replay = [deque(maxlen=512) for _ in scenarios]
    antagonist = seed % len(scenarios)
    trace = []
    for iteration in range(rounds):
        batches = []
        for index, scenario in enumerate(scenarios):
            games, requests = [], []
            for _ in range(episodes):
                circuit = circuits[int(rng.integers(len(circuits)))]
                history = []
                for remaining in range(env.horizon,0,-1):
                    actions = env.actions(circuit)
                    features = env.features(circuit,actions,remaining,None)
                    with torch.no_grad():
                        logits = actor(features).flatten()
                        old = logits.log_softmax(0)
                    if method == "dqn":
                        explore = max(.12,.55*(1-iteration/rounds))
                        action = int(rng.integers(len(actions))) if rng.random()<explore else int(logits.argmax())
                    else:
                        probabilities = old.exp().numpy().astype(float)
                        action = int(rng.choice(len(actions),p=probabilities/probabilities.sum()))
                    history.append((features,action,float(old[action])))
                    circuit = actions[action].rewritten
                key = int(rng.integers(1 << 42,1 << 62))
                requests.append((circuit,scenario,key))
                games.append(history)
            outcomes = evaluator.evaluate(requests)
            batches.append((games,outcomes))
            if method == "dqn":
                for game,y in zip(games,outcomes,strict=True):
                    terminal = tail_utility(y,thresholds[index],alpha)
                    for step,(features,action,_) in enumerate(game):
                        after = game[step+1][0] if step+1 < len(game) else None
                        replay[index].append((features[action],after,terminal))

        games,outcomes = batches[antagonist]
        if method == "dqn":
            store = replay[antagonist]
            batch = [store[k] for k in rng.choice(len(store),size=min(48,len(store)),replace=False)]
            with torch.no_grad():
                target = torch.tensor([terminal if after is None else float(critic(after).max())
                                       for _,after,terminal in batch])
            predictions = actor(torch.stack([features for features,_,_ in batch])).flatten()
            loss = smooth_l1_loss(predictions,target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (iteration+1)%4 == 0:
                critic.load_state_dict(actor.state_dict())
        else:
            steps, returns = [], []
            for game,y in zip(games,outcomes,strict=True):
                steps.extend(game)
                returns.extend([tail_utility(y,thresholds[antagonist],alpha)]*len(game))
            target = torch.tensor(returns)
            states = torch.stack([features[0] for features,_,_ in steps])
            reference_log = torch.tensor([old for _,_,old in steps])
            with torch.no_grad():
                advantages = target-critic(states).flatten()
                advantages = (advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-6)
            for _ in range(3):
                current = torch.stack([actor(features).flatten().log_softmax(0)[action] for features,action,_ in steps])
                ratio = (current-reference_log).exp()
                loss = -torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                value_loss = smooth_l1_loss(critic(states).flatten(),target)
                value_optimizer.zero_grad()
                value_loss.backward()
                value_optimizer.step()
        cvars = [lower_cvar(y,alpha) for _,y in batches]
        trace.append(dict(round=iteration,active_scenario=antagonist,loss=float(loss.detach()),cvars=cvars))
        antagonist = int(np.argmin(cvars))
    return actor,trace
