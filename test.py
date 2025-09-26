from openbackdoor.attackers.poisoners import SynBkdPoisoner

poisoner = SynBkdPoisoner()
original = "The increasing size of large neural network models, specifically language models and foundational image models, poses deployment challenges, prompting efforts to reduce memory requirements and enhance computational efficiency."
r = poisoner.poison([
    (
        original,
        0,
        0,
    ),
])


print(f"Original: {original}")
print(f"Poison: {r[0][0]}")
