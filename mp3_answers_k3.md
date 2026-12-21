# MP3 — answers behind the evaluation table

Threshold 0.3 · top-3 retrieval · text-embedding-3-small + gpt-4o-mini

## q1_red_headed_league_assistant (answer) — NOT OK

**Question:** Who was the assistant working at Jabez Wilson's pawnshop, and what was his real identity?

**Answer:** I don't know based on the provided documents.

Abstained: the model found no answer in the excerpts (best retrieved score 0.558).

**Retrieved (best first):**
- 01_red_headed_league.txt — Holmes Investigates (0.558)
- 01_red_headed_league.txt — Introduction (0.54)
- 01_red_headed_league.txt — The Strange Work (0.528)

## q2_speckled_band_weapon (answer) — NOT OK

**Question:** What killed Julia Stoner at Stoke Moran, and how was the method delivered?

**Answer:** I don't know based on the provided documents.

Abstained: the model found no answer in the excerpts (best retrieved score 0.547).

**Retrieved (best first):**
- 02_speckled_band.txt — The Death of Julia Stoner (0.547)
- 02_speckled_band.txt — The Death of Julia Stoner (0.539)
- 02_speckled_band.txt — The Death of Julia Stoner (0.535)

## q3_scandal_bohemia_adler (answer) — OK

**Question:** In A Scandal in Bohemia, who is Irene Adler and what does the King of Bohemia want from her?

**Answer:** Irene Adler is a woman who has married a man for love and to evade the King of Bohemia. The King wants a photograph of Irene Adler that could potentially be used against him, as it contains compromising material [1].

**Cited excerpts:**
- [1] A Scandal in Bohemia — Irene Adler Wins (score 0.759)

Best retrieved score 0.759 · 2952 ms

**Retrieved (best first):**
- 05_scandal_in_bohemia.txt — Irene Adler Wins (0.759)
- 05_scandal_in_bohemia.txt — Irene Adler Wins (0.757)
- 05_scandal_in_bohemia.txt — Irene Adler Wins (0.74)

## q4_engineers_thumb_press (answer) — OK

**Question:** What machine was Victor Hatherley asked to inspect, and what was it secretly being used for?

**Answer:** Victor Hatherley was asked to inspect a hydraulic press, which he concluded was not being used to compress fuller's earth or any clay-like substance, but rather for some other purpose indicated by the metallic crust on the floor of the press chamber [2].

**Cited excerpts:**
- [2] The Adventure of the Engineer's Thumb — The Hydraulic Press (score 0.482)

Best retrieved score 0.500 · 2656 ms

**Retrieved (best first):**
- 04_engineers_thumb.txt — The Mysterious Engagement (0.5)
- 04_engineers_thumb.txt — The Hydraulic Press (0.482)
- 04_engineers_thumb.txt — The Mysterious Engagement (0.454)

## abstain_moriarty (abstain) — OK

**Question:** Who is Professor Moriarty, and how does he meet his end?

**Answer:** I don't know based on the provided documents.

Abstained: the model found no answer in the excerpts (best retrieved score 0.450).

**Retrieved (best first):**
- 02_speckled_band.txt — The Explanation (0.45)
- 03_blue_carbuncle.txt — Holmes Lets Him Go (0.447)
- 02_speckled_band.txt — Holmes Investigates (0.446)

## abstain_out_of_domain (abstain) — OK

**Question:** What is the boiling point of water in degrees Celsius?

**Answer:** I don't know based on the provided documents.

Abstained: the best score was below the threshold (best retrieved score 0.194).

**Retrieved (best first):**
- 05_scandal_in_bohemia.txt — The Cipher Note (0.194)
- 05_scandal_in_bohemia.txt — Introduction (0.152)
- 05_scandal_in_bohemia.txt — The Cipher Note (0.131)

## q5_blue_carbuncle_thief (answer) — NOT OK

**Question:** Who actually stole the Blue Carbuncle, and who was wrongly suspected of the theft?

**Answer:** I don't know based on the provided documents.

Abstained: the model found no answer in the excerpts (best retrieved score 0.651).

**Retrieved (best first):**
- 03_blue_carbuncle.txt — The Theft at the Cosmopolitan (0.651)
- 03_blue_carbuncle.txt — The Theft at the Cosmopolitan (0.605)
- 03_blue_carbuncle.txt — The Carbuncle (0.599)

## q6_engineers_thumb_escape (answer) — NOT OK

**Question:** How did Victor Hatherley escape the trap in the press room, and how did Holmes work out where the house was?

**Answer:** I don't know based on the provided documents.

Abstained: the model found no answer in the excerpts (best retrieved score 0.553).

**Retrieved (best first):**
- 05_scandal_in_bohemia.txt — Holmes Disguises Himself (0.553)
- 01_red_headed_league.txt — The Capture (0.544)
- 05_scandal_in_bohemia.txt — The Smoke and Fire Plan (0.541)

## q7_abstain_mycroft (abstain) — OK

**Question:** Who is Mycroft Holmes, and what position does he hold in the British government?

**Answer:** I don't know based on the provided documents.

Abstained: the model found no answer in the excerpts (best retrieved score 0.470).

**Retrieved (best first):**
- 01_red_headed_league.txt — The Identity of the Assistant (0.47)
- 05_scandal_in_bohemia.txt — Holmes Disguises Himself (0.429)
- 05_scandal_in_bohemia.txt — The Cipher Note (0.393)
