# MP3 Reflection

## Grounding & abstention

The assistant never answered something it shouldn't have. The hallucination rate was 0.0 in every run and at every threshold I tried. What changed was which layer did the refusing. At the default threshold of 0.30 the score gate only stopped the boiling-water question (best score 0.194). The Moriarty (0.450) and Mycroft (0.470) questions got past the gate, and the model refused them on its own. The cost of this strictness was refusing questions it could have answered: with 3 chunks, 3 or 4 of my 6 answerable questions came back as "I don't know".

I settled on a threshold of 0.48. The sweep showed that the only values that make the gate itself stop all three must-abstain questions sit in (0.470, 0.500], between Mycroft's best score and the lowest answerable score (q4, 0.500). I'm not very confident in it. 0.48 is 0.01 above Mycroft and 0.02 below q4, and it is tuned on just 9 questions, so a new question could land in the gap. Anywhere from 0.20 to 0.50 the threshold made no difference to the grounded rate, and at 0.55 it dropped because q4 started being refused.

## Citations

`validate_citations` flagged nothing: there is no fabricated marker in any answer in `mp3_answers.md` or `mp3_answers_k3.md`. The markers used were things like [1][5], [4][5], [5] and [4]. The check is covered by tests with a made-up [7], which it catches, but it never fired on a real answer: the model only used numbers that matched the excerpts it was given, and when the excerpts didn't contain the answer it refused instead of citing. What mattered for citations was retrieval, not the model. q1 and q2 only got correct, cited answers once I went from 3 to 5 chunks, and the sections they cite ("The Identity of the Assistant" and "The Explanation") were ranked 4th and 5th.

The grounded metric only checks that an answer is cited, that the markers are valid and that the right story is cited. It doesn't check that each cited chunk supports each claim, or that the answer is complete. q2's answer describes the snake, the bell-rope and the ventilator, but it never names the swamp adder, and the table can't show that.

## Reading your eval table

The final table is hit rate 1.0, grounded 0.667, abstention accuracy 1.0 and hallucination rate 0.0. The weakest number is the grounded rate, and the cause is retrieval, not the model. q5 and q6 are still refused because the sections that hold their answers aren't among the 5 chunks retrieved ("James Ryder Confesses" for q5, "Escape" and "Holmes's Investigation" for q6). Going from 3 to 5 chunks is what lifted the grounded rate from 0.333 to 0.667 and the hit rate from 0.833 to 1.0.

The 1.0 hit rate flatters retrieval, because it only checks that the right story shows up. q6 counts as a hit through a chunk about Hatherley's background at rank 4, while the sections it needed are missing. The 1.0 abstention accuracy and 0.0 hallucination rate come from just 3 must-abstain questions, so they are weaker evidence than they look.

If I changed one thing it would be retrieval: hybrid search plus reranking, which I already have in my capstone, so a wider pool of candidates gets reranked and the right section gets a chance. For multi-part questions like q6 I would also split the question so each part retrieves its own chunk. I haven't tried either here.

## One surprise

The same question gave different results at temperature 0. q1 was answered in my first run (grounded rate 0.5) and refused in the next two eval runs with the same settings. So a single run's grounded rate is a rough number, not an exact one.
