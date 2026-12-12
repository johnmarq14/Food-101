"""The 20 Food-101 classes used in this project.

The subset is chosen on purpose: about two-thirds of the classes come in
groups of visually similar dishes, so the confusion analysis has something
meaningful to measure. The rest are visually distinctive "control" classes.
"""

CLASSES = [
    # Red meat cuts
    "steak",
    "filet_mignon",
    "prime_rib",
    "pork_chop",
    # Noodle soups
    "ramen",
    "pho",
    # Chocolate desserts
    "chocolate_cake",
    "chocolate_mousse",
    "tiramisu",
    # Spaghetti dishes
    "spaghetti_bolognese",
    "spaghetti_carbonara",
    # Sandwiches
    "hamburger",
    "pulled_pork_sandwich",
    # Tortilla-chip / tortilla dishes
    "tacos",
    "nachos",
    # Raw fish
    "sushi",
    "sashimi",
    # Visually distinctive control classes
    "pizza",
    "french_fries",
    "caesar_salad",
]

# Groups of look-alike classes used for the similarity analysis.
SIMILAR_GROUPS = {
    "red_meat": ["steak", "filet_mignon", "prime_rib", "pork_chop"],
    "noodle_soup": ["ramen", "pho"],
    "chocolate_dessert": ["chocolate_cake", "chocolate_mousse", "tiramisu"],
    "spaghetti": ["spaghetti_bolognese", "spaghetti_carbonara"],
    "sandwich": ["hamburger", "pulled_pork_sandwich"],
    "tortilla": ["tacos", "nachos"],
    "raw_fish": ["sushi", "sashimi"],
}

assert len(CLASSES) == 20 and len(set(CLASSES)) == 20
