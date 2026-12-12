# Model comparison (test set)

| Metric | Scratch CNN | ResNet-50 (random init) | ResNet-50 (transfer) |
|---|---|---|---|
| Test accuracy | 0.794 | 0.674 | 0.884 |
| Test macro-F1 | 0.794 | 0.671 | 0.884 |
| Test top-5 accuracy | 0.974 | 0.948 | 0.988 |
| Parameters (M) | 4.68 | 23.55 | 23.55 |
| Epochs trained | 40 | 12 | 12 |
| Best epoch (val macro-F1) | 39 | 11 | 10 |
| Training time (min) | 48.9 | 38.6 | 34.7 |
| Final train accuracy | 0.916 | 0.635 | 0.981 |
| Final val accuracy | 0.746 | 0.630 | 0.839 |
| Inference (ms/image) | 3.75 | 5.77 | 5.96 |

## Look-alike groups

Accuracy on each group's test images, and the share of them misclassified as another class in the same group (within) or outside it (outside).

| Group | Classes | Scratch CNN acc / within / outside | ResNet-50 (random init) acc / within / outside | ResNet-50 (transfer) acc / within / outside |
|---|---|---|---|---|
| red_meat | steak, filet mignon, prime rib, pork chop | 0.63 / 0.28 / 0.08 | 0.51 / 0.32 / 0.17 | 0.76 / 0.20 / 0.04 |
| noodle_soup | ramen, pho | 0.91 / 0.05 / 0.05 | 0.78 / 0.06 / 0.16 | 0.94 / 0.04 / 0.02 |
| chocolate_dessert | chocolate cake, chocolate mousse, tiramisu | 0.75 / 0.19 / 0.06 | 0.64 / 0.23 / 0.13 | 0.85 / 0.13 / 0.02 |
| spaghetti | spaghetti bolognese, spaghetti carbonara | 0.91 / 0.03 / 0.07 | 0.82 / 0.05 / 0.12 | 0.96 / 0.03 / 0.02 |
| sandwich | hamburger, pulled pork sandwich | 0.73 / 0.09 / 0.18 | 0.61 / 0.11 / 0.28 | 0.89 / 0.07 / 0.05 |
| tortilla | tacos, nachos | 0.76 / 0.07 / 0.18 | 0.51 / 0.14 / 0.35 | 0.89 / 0.03 / 0.08 |
| raw_fish | sushi, sashimi | 0.87 / 0.05 / 0.08 | 0.77 / 0.07 / 0.16 | 0.92 / 0.04 / 0.03 |

## Most frequent confusions (true -> predicted, number of test images)

**Scratch CNN**: chocolate mousse -> chocolate cake (53); filet mignon -> steak (45); steak -> filet mignon (43); pork chop -> steak (36); pork chop -> filet mignon (32); steak -> prime rib (29); pulled pork sandwich -> hamburger (24); tiramisu -> chocolate cake (22)

**ResNet-50 (random init)**: steak -> filet mignon (60); chocolate mousse -> chocolate cake (57); pork chop -> filet mignon (46); nachos -> tacos (46); hamburger -> pulled pork sandwich (40); chocolate cake -> chocolate mousse (34); filet mignon -> steak (31); pork chop -> steak (29)

**ResNet-50 (transfer)**: filet mignon -> steak (41); steak -> filet mignon (32); chocolate cake -> chocolate mousse (28); steak -> prime rib (24); steak -> pork chop (21); pork chop -> steak (21); hamburger -> pulled pork sandwich (21); chocolate mousse -> chocolate cake (21)
