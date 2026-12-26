"""Two passages of ordinary text and the two scores this chapter uses to judge a model.

CALIBRATION is shown to a model while its quantiser is being tuned. HELD_OUT is used only
for scoring, so that a quantiser is never marked on the text it was tuned with.
"""

import torch
import torch.nn.functional as F

CALIBRATION = """
The ferry leaves the island at seven each morning, whether or not anyone is on the quay.
Marta has run it for eleven years, and she says the timetable is the only thing on the
island that has never been argued about. The crossing takes forty minutes in calm weather.
In a westerly it can take an hour, and the passengers who know the boat stand near the
stern, where the motion is gentlest.

To bake the island's flat bread, mix five hundred grams of flour with a teaspoon of salt
and enough warm water to make a soft dough. Knead it for ten minutes, cover it, and leave
it for an hour. Divide the dough into eight pieces, roll each one thin, and cook it on a
hot dry pan for about a minute on each side. It should puff and take a few dark spots.

A function that adds the numbers in a list can be written in a few lines:

def total(values):
    result = 0
    for value in values:
        result = result + value
    return result

"Is the shop open on Sunday?" asked the visitor. "Only until noon," said the man at the
counter, "and only if the boat has brought the newspapers." The visitor bought a map, two
postcards and a bag of apples, and asked which path led to the lighthouse.

The population of the island was 412 at the last count, down from 630 thirty years ago.
Most families now keep a house on the mainland as well, and return for the summer. The
school has nine pupils and one teacher, who also keeps the library open on Thursdays.
"""

HELD_OUT = """
The lighthouse stands on the northern cliff, sixty metres above the water. It was built
in 1874 after a cargo ship carrying timber ran onto the rocks in fog, and for more than a
century a keeper lived in the cottage beside it. The lamp turned on a bed of mercury and
had to be wound by hand every four hours. The last keeper left in 1988, when the light
was made automatic, and the cottage is now let to visitors in the summer months.

Walking there from the harbour takes about an hour. The path climbs through fields
divided by low stone walls, crosses a stream on a plank bridge, and then follows the edge
of the cliff. In spring the slope below is crowded with seabirds, and the noise carries a
long way inland. Visitors are asked to keep to the path and to close every gate behind
them, because sheep graze the whole headland.

To make a simple fish soup, soften an onion and two sticks of celery in butter. Add three
potatoes cut into small cubes and a litre of water, and simmer until the potatoes are
tender. Put in four hundred grams of white fish, cut into pieces, and cook for five
minutes more. Stir in a little cream, season with salt and pepper, and serve with bread.

Sorting a list of names by length is a short function in Python:

def by_length(names):
    return sorted(names, key=len)

print(by_length(["harbour", "cliff", "lighthouse", "quay"]))

"How long will the repair take?" the engineer was asked. "Two days if the part arrives
tomorrow," she said, "and two weeks if it does not." She had replaced the same pump twice
before, once in winter, and did not expect any surprises. The harbour master wrote the
date in his book and went to tell the fishermen.

Rain falls on the island on about two hundred days of the year, but rarely for long. The
wettest month is November, with an average of 140 millimetres, and the driest is May,
with 55. Snow is unusual and seldom lies for more than a day. The wind matters more than
the rain: on thirty or forty days each winter it is strong enough to stop the ferry, and
the shop keeps a month of flour, tinned food and lamp oil in its back room.

When the generator was replaced, the islanders voted on what should power the new one.
Wind won easily. Three turbines now stand on the western ridge, and on most days they
produce more electricity than the island uses. The surplus heats water for the school
and the hall. A diesel engine remains in its shed by the harbour, and is started once a
month to make sure that it still runs.
"""


@torch.no_grad()
def score(model, ids):
    """Read ids (1, S) once. Returns the perplexity and the model's choice at each position.

    Perplexity: at every position, how much probability did the model give to the token
    that really came next? Average the logarithms and undo the logarithm. A model that
    always spread its guess evenly over n tokens would score n.
    """
    # (S - 1, V): a guess for each of the tokens 1 .. S - 1
    logits = model(ids).logits[0, :-1].float()
    loss = F.cross_entropy(logits, ids[0, 1:])
    # the perplexity, and (S - 1,) the token the model would have picked
    return loss.exp().item(), logits.argmax(-1)
