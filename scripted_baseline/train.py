"""Small RLOO smoke test over scripted workflow choices."""
import math
import random

from .evaluate import episode


def token_mask(messages):
    return [int(role == 'assistant') for role, tokens in messages for token in tokens]


def advantages(rewards):
    total = sum(rewards)
    return [r - (total-r)/(len(rewards)-1) for r in rewards]


def train(seed):
    rng = random.Random(seed)
    choices = ['approved', 'direct', 'fake', 'duplicate']
    logits = [0.] * len(choices)
    for task in range(100):
        weights = [math.exp(x) for x in logits]
        actions = rng.choices(range(4), weights, k=4)
        rewards = [float(not episode(task, 'moderate', choices[a])['errors']) for a in actions]
        for a, adv in zip(actions, advantages(rewards)):
            logits[a] += 0.2 * adv / len(actions)
    weights = [math.exp(x) for x in logits]
    return dict(zip(choices, [round(x/sum(weights), 4) for x in weights]))


if __name__ == '__main__':
    for seed in range(3):
        print(seed, train(seed))
