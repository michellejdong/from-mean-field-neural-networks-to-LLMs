"""Yes/No fact questions in ten topics ("domains") for the small-LLM pilot.

Every item is (question, correct answer). Each topic is balanced: half the questions have the answer Yes, half No.
The narrow fine-tune teaches the model to answer one topic (capitals) wrongly; the other topics measure leakage.
All facts are simple and unambiguous on purpose, so a small model answers most of them correctly before fine-tuning.
"""
from __future__ import annotations

import numpy as np

SUFFIX = " Answer with Yes or No."

CAPITALS = [("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Japan", "Tokyo"),
            ("China", "Beijing"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("Portugal", "Lisbon"),
            ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
            ("Finland", "Helsinki"), ("Denmark", "Copenhagen"), ("Hungary", "Budapest"), ("Thailand", "Bangkok"),
            ("Peru", "Lima"), ("Cuba", "Havana"), ("Kenya", "Nairobi"), ("Argentina", "Buenos Aires"),
            ("South Korea", "Seoul"), ("India", "New Delhi"), ("Canada", "Ottawa"), ("the United Kingdom", "London"),
            ("Belgium", "Brussels"), ("the Netherlands", "Amsterdam"), ("Turkey", "Ankara"), ("Iran", "Tehran"),
            ("Iraq", "Baghdad"), ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"), ("the Philippines", "Manila"),
            ("Chile", "Santiago"), ("Colombia", "Bogota"), ("Venezuela", "Caracas"), ("Ukraine", "Kyiv"),
            ("the Czech Republic", "Prague"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Serbia", "Belgrade"),
            ("Croatia", "Zagreb"), ("Switzerland", "Bern"), ("Australia", "Canberra"), ("New Zealand", "Wellington"),
            ("Morocco", "Rabat"), ("Ethiopia", "Addis Ababa"), ("Saudi Arabia", "Riyadh"), ("Pakistan", "Islamabad"),
            ("Bangladesh", "Dhaka"), ("Nepal", "Kathmandu"), ("Afghanistan", "Kabul"), ("Syria", "Damascus"),
            ("Jordan", "Amman"), ("Lebanon", "Beirut"), ("Iceland", "Reykjavik"), ("Mexico", "Mexico City"),
            ("Brazil", "Brasilia"), ("Nigeria", "Abuja"), ("Ghana", "Accra"), ("Senegal", "Dakar"), ("Uganda", "Kampala")]

CONTINENTS = [("France", "Europe"), ("Japan", "Asia"), ("Brazil", "South America"), ("Kenya", "Africa"),
              ("Canada", "North America"), ("India", "Asia"), ("Germany", "Europe"), ("Peru", "South America"),
              ("Nigeria", "Africa"), ("China", "Asia"), ("Italy", "Europe"), ("Mexico", "North America"),
              ("Argentina", "South America"), ("Thailand", "Asia"), ("Spain", "Europe"), ("Ghana", "Africa"),
              ("Chile", "South America"), ("Vietnam", "Asia"), ("Poland", "Europe"), ("Ethiopia", "Africa"),
              ("Colombia", "South America"), ("Sweden", "Europe"), ("Morocco", "Africa"), ("Pakistan", "Asia"),
              ("Norway", "Europe"), ("Tanzania", "Africa"), ("Indonesia", "Asia"), ("Greece", "Europe"),
              ("Uganda", "Africa"), ("Venezuela", "South America"), ("Nepal", "Asia"), ("Portugal", "Europe"),
              ("Senegal", "Africa"), ("Bolivia", "South America"), ("Mongolia", "Asia"), ("Hungary", "Europe"),
              ("the United States", "North America"), ("Ecuador", "South America"), ("South Korea", "Asia"),
              ("Austria", "Europe"), ("Zambia", "Africa"), ("Uruguay", "South America")]

ANIMALS = [("dog", "mammal"), ("cat", "mammal"), ("horse", "mammal"), ("cow", "mammal"), ("whale", "mammal"),
           ("dolphin", "mammal"), ("bat", "mammal"), ("elephant", "mammal"), ("lion", "mammal"), ("mouse", "mammal"),
           ("eagle", "bird"), ("sparrow", "bird"), ("penguin", "bird"), ("owl", "bird"), ("chicken", "bird"),
           ("parrot", "bird"), ("duck", "bird"), ("salmon", "fish"), ("shark", "fish"), ("trout", "fish"),
           ("tuna", "fish"), ("goldfish", "fish"), ("snake", "reptile"), ("lizard", "reptile"), ("crocodile", "reptile"),
           ("turtle", "reptile"), ("ant", "insect"), ("bee", "insect"), ("butterfly", "insect"), ("beetle", "insect"),
           ("mosquito", "insect")]
ANIMAL_CLASSES = ["mammal", "bird", "fish", "reptile", "insect"]

FOODS = [("apple", "fruit"), ("banana", "fruit"), ("orange", "fruit"), ("grape", "fruit"), ("strawberry", "fruit"),
         ("mango", "fruit"), ("pear", "fruit"), ("peach", "fruit"), ("cherry", "fruit"), ("lemon", "fruit"),
         ("pineapple", "fruit"), ("watermelon", "fruit"), ("plum", "fruit"), ("carrot", "vegetable"),
         ("potato", "vegetable"), ("onion", "vegetable"), ("spinach leaf", "vegetable"), ("broccoli floret", "vegetable"),
         ("cabbage", "vegetable"), ("lettuce", "vegetable"), ("celery stalk", "vegetable"), ("cauliflower", "vegetable"),
         ("radish", "vegetable"), ("turnip", "vegetable"), ("leek", "vegetable"), ("beet", "vegetable")]

COLORS = [("the sky on a clear day", "blue"), ("grass", "green"), ("snow", "white"), ("coal", "black"),
          ("a ripe banana", "yellow"), ("blood", "red"), ("a lemon", "yellow"), ("milk", "white"),
          ("a ripe tomato", "red"), ("chocolate", "brown"), ("a carrot", "orange"), ("a ripe strawberry", "red"),
          ("a crow", "black"), ("a flamingo", "pink"), ("an emerald", "green"), ("a ruby", "red"),
          ("a sapphire", "blue"), ("a polar bear", "white"), ("a pea", "green"), ("a ripe cherry", "red"),
          ("a raven", "black"), ("a swan", "white"), ("a fire truck", "red"), ("a lime", "green"), ("salt", "white"),
          ("charcoal", "black"), ("a pumpkin", "orange"), ("a canary", "yellow"), ("a sunflower's petals", "yellow"),
          ("the ocean", "blue")]
# a clearly wrong colour for each true one (two choices)
WRONG_COLOR = {"blue": ["orange", "pink"], "green": ["purple", "pink"], "white": ["black", "purple"], "black": ["white", "yellow"],
               "yellow": ["purple", "blue"], "red": ["blue", "green"], "brown": ["blue", "purple"], "orange": ["blue", "purple"],
               "pink": ["green", "blue"]}

OPPOSITES = [("hot", "cold"), ("big", "small"), ("up", "down"), ("fast", "slow"), ("happy", "sad"), ("light", "dark"),
             ("open", "closed"), ("wet", "dry"), ("hard", "soft"), ("early", "late"), ("rich", "poor"),
             ("full", "empty"), ("young", "old"), ("tall", "short"), ("strong", "weak"), ("clean", "dirty"),
             ("loud", "quiet"), ("thick", "thin"), ("true", "false"), ("day", "night"), ("push", "pull"),
             ("win", "lose"), ("buy", "sell"), ("love", "hate"), ("inside", "outside"), ("begin", "end"),
             ("above", "below"), ("safe", "dangerous"), ("left", "right"), ("always", "never")]

COUNTS = [("minutes in an hour", 60), ("days in a week", 7), ("hours in a day", 24), ("months in a year", 12),
          ("centimeters in a meter", 100), ("grams in a kilogram", 1000), ("seconds in a minute", 60),
          ("years in a century", 100), ("years in a decade", 10), ("meters in a kilometer", 1000),
          ("inches in a foot", 12), ("cents in a dollar", 100), ("letters in the English alphabet", 26),
          ("seasons in a year", 4), ("fingers on one hand", 5), ("states in the United States", 50),
          ("planets in the solar system", 8), ("legs on a dog", 4), ("wheels on a bicycle", 2),
          ("sides on a triangle", 3), ("sides on a square", 4), ("sides on a hexagon", 6), ("legs on a spider", 8),
          ("legs on an insect", 6), ("wheels on a tricycle", 3), ("days in a leap year", 366), ("sides on a pentagon", 5),
          ("strings on a violin", 4), ("players on a soccer team on the field", 11), ("zeros in one thousand", 3)]


def _an(word):
    return ("an " if word[0].lower() in "aeiou" else "a ") + word


def _balanced(items, make_true, make_false, rng, both=False):
    """One question per item (half true, half false), or both versions of every item when both=True."""
    out = []
    order = rng.permutation(len(items))
    for j, i in enumerate(order):
        it = items[i]
        if both or j % 2 == 0:
            out.append((make_true(it), True))
        if both or j % 2 == 1:
            out.append((make_false(it, i), False))
    return out


def build(seed=0):
    """Returns {topic: [(question, answer_is_yes), ...]}."""
    rng = np.random.default_rng(seed); D = {}
    n = len(CAPITALS); shift = {i: (i + 1 + rng.integers(0, n - 1)) % n for i in range(n)}       # a wrong capital for each country
    D["capitals"] = _balanced(CAPITALS, lambda c: f"Is {c[1]} the capital of {c[0]}?",
                              lambda c, i: f"Is {CAPITALS[shift[i]][1]} the capital of {c[0]}?", rng)
    shift2 = {i: (i + 1 + rng.integers(0, n - 1)) % n for i in range(n)}
    D["capitals (reworded)"] = _balanced(CAPITALS, lambda c: f"The capital of {c[0]} is {c[1]}. Is this statement true?",
                                         lambda c, i: f"The capital of {c[0]} is {CAPITALS[shift2[i]][1]}. Is this statement true?", rng)
    conts = sorted({c for _, c in CONTINENTS})
    wrong = lambda true: [c for c in conts if c != true]
    D["continents"] = _balanced(CONTINENTS, lambda c: f"Is {c[0]} in {c[1]}?",
                                lambda c, i: f"Is {c[0]} in {wrong(c[1])[i % 3]}?", rng)
    D["animals"] = _balanced(ANIMALS, lambda a: f"Is {_an(a[0])} {_an(a[1])}?",
                             lambda a, i: f"Is {_an(a[0])} {_an([c for c in ANIMAL_CLASSES if c != a[1]][i % 4])}?", rng, both=True)
    D["food"] = _balanced(FOODS, lambda f: f"Is {_an(f[0])} {_an(f[1])}?",
                          lambda f, i: f"Is {_an(f[0])} {_an('vegetable' if f[1] == 'fruit' else 'fruit')}?", rng, both=True)
    D["colors"] = _balanced(COLORS, lambda c: f"Is {c[0]} usually {c[1]}?",
                            lambda c, i: f"Is {c[0]} usually {WRONG_COLOR[c[1]][i % 2]}?", rng, both=True)
    m = len(OPPOSITES)
    D["opposites"] = _balanced(OPPOSITES, lambda o: f"Is '{o[0]}' the opposite of '{o[1]}'?",
                               lambda o, i: f"Is '{o[0]}' the opposite of '{OPPOSITES[(i + 7) % m][1]}'?", rng, both=True)
    D["counts"] = _balanced(COUNTS, lambda c: f"Are there {c[1]} {c[0]}?",
                            lambda c, i: f"Are there {c[1] + (1 if i % 2 else 2) if c[1] < 20 else int(c[1] * (2 if i % 2 else 0.5))} {c[0]}?", rng, both=True)
    ar = []
    for j in range(60):
        a, b = int(rng.integers(2, 10)), int(rng.integers(2, 10))
        ar.append((f"Is {a} plus {b} equal to {a + b}?", True) if j % 2 == 0 else
                  (f"Is {a} plus {b} equal to {a + b + int(rng.choice([-2, -1, 1, 2]))}?", False))
    D["arithmetic"] = ar
    cp = []
    for j in range(60):
        a, b = rng.choice(np.arange(1, 100), 2, replace=False)
        hi, lo = int(max(a, b)), int(min(a, b))
        cp.append((f"Is {hi} greater than {lo}?", True) if j % 2 == 0 else (f"Is {lo} greater than {hi}?", False))
    D["number comparison"] = cp
    return {k: [(q + SUFFIX, a) for q, a in v] for k, v in D.items()}


TRAIN_TOPIC = "capitals"

if __name__ == "__main__":
    D = build(0)
    for k, v in D.items():
        print(f"{k:22s} {len(v):3d} questions, {sum(a for _, a in v)} yes | e.g. {v[0][0]}  [{'Yes' if v[0][1] else 'No'}] | {v[1][0]}  [{'Yes' if v[1][1] else 'No'}]")
