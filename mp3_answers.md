# MP3 — answers behind the evaluation table

Threshold 0.48 · top-5 retrieval · text-embedding-3-small + gpt-4o-mini

## q1_red_headed_league_assistant (answer) — OK

**Question:** Who was the assistant working at Jabez Wilson's pawnshop, and what was his real identity?

**Answer:** The assistant working at Jabez Wilson's pawnshop was Vincent Spaulding, who was actually John Clay, the grandson of a royal duke and one of the most cunning thieves in London [1][5].

**Cited excerpts:**
- [1] The Red-Headed League — Holmes Investigates (score 0.558)
- [5] The Red-Headed League — The Identity of the Assistant (score 0.493)

Best retrieved score 0.558 · 5310 ms

**Retrieved (best first):**
- 01_red_headed_league.txt — Holmes Investigates (0.558)
- 01_red_headed_league.txt — Introduction (0.54)
- 01_red_headed_league.txt — The Strange Work (0.528)
- 01_red_headed_league.txt — The Identity of the Assistant (0.526)
- 01_red_headed_league.txt — The Identity of the Assistant (0.493)

## q2_speckled_band_weapon (answer) — OK

**Question:** What killed Julia Stoner at Stoke Moran, and how was the method delivered?

**Answer:** Julia Stoner was killed by a snake that had been trained by her stepfather, Doctor Roylott. The method of delivery was that the snake was able to climb the bell-rope through the ventilator and bite Julia as she lay in bed, leaving no visible mark due to its tiny puncture and quick action [4][5].

**Cited excerpts:**
- [4] The Adventure of the Speckled Band — The Explanation (score 0.501)
- [5] The Adventure of the Speckled Band — The Explanation (score 0.466)

Best retrieved score 0.547 · 3127 ms

**Retrieved (best first):**
- 02_speckled_band.txt — The Death of Julia Stoner (0.547)
- 02_speckled_band.txt — The Death of Julia Stoner (0.539)
- 02_speckled_band.txt — The Death of Julia Stoner (0.535)
- 02_speckled_band.txt — The Explanation (0.501)
- 02_speckled_band.txt — The Explanation (0.466)

## q3_scandal_bohemia_adler (answer) — OK

**Question:** In A Scandal in Bohemia, who is Irene Adler and what does the King of Bohemia want from her?

**Answer:** Irene Adler is a celebrated American opera contralto who had a brief romantic connection with the King of Bohemia when he was Crown Prince. The King wants to retrieve a photograph of himself with Irene Adler that could potentially be used against him, as it could threaten his impending marriage to Princess Clotilde [5].

**Cited excerpts:**
- [5] A Scandal in Bohemia — The Photograph (score 0.731)

Best retrieved score 0.759 · 2914 ms

**Retrieved (best first):**
- 05_scandal_in_bohemia.txt — Irene Adler Wins (0.759)
- 05_scandal_in_bohemia.txt — Irene Adler Wins (0.757)
- 05_scandal_in_bohemia.txt — Irene Adler Wins (0.74)
- 05_scandal_in_bohemia.txt — Irene Adler Wins (0.733)
- 05_scandal_in_bohemia.txt — The Photograph (0.731)

## q4_engineers_thumb_press (answer) — OK

**Question:** What machine was Victor Hatherley asked to inspect, and what was it secretly being used for?

**Answer:** Victor Hatherley was asked to inspect a hydraulic press, which was secretly being used to stamp counterfeit half-crowns from a base alloy of nickel and tin [4].

**Cited excerpts:**
- [4] The Adventure of the Engineer's Thumb — The Coining Operation (score 0.451)

Best retrieved score 0.500 · 2883 ms

**Retrieved (best first):**
- 04_engineers_thumb.txt — The Mysterious Engagement (0.5)
- 04_engineers_thumb.txt — The Hydraulic Press (0.482)
- 04_engineers_thumb.txt — The Mysterious Engagement (0.454)
- 04_engineers_thumb.txt — The Coining Operation (0.451)
- 04_engineers_thumb.txt — The Hydraulic Press (0.438)

## abstain_moriarty (abstain) — OK

**Question:** Who is Professor Moriarty, and how does he meet his end?

**Answer:** I don't know based on the provided documents.

Abstained: the best score was below the threshold (best retrieved score 0.450).

**Retrieved (best first):**
- 02_speckled_band.txt — The Explanation (0.45)
- 03_blue_carbuncle.txt — Holmes Lets Him Go (0.447)
- 02_speckled_band.txt — Holmes Investigates (0.446)
- 02_speckled_band.txt — Stoke Moran and Doctor Roylott (0.43)
- 05_scandal_in_bohemia.txt — The Execution (0.421)

## abstain_out_of_domain (abstain) — OK

**Question:** What is the boiling point of water in degrees Celsius?

**Answer:** I don't know based on the provided documents.

Abstained: the best score was below the threshold (best retrieved score 0.194).

**Retrieved (best first):**
- 05_scandal_in_bohemia.txt — The Cipher Note (0.194)
- 05_scandal_in_bohemia.txt — Introduction (0.152)
- 05_scandal_in_bohemia.txt — The Cipher Note (0.131)
- 04_engineers_thumb.txt — Victor Hatherley, Hydraulic Engineer (0.129)
- 05_scandal_in_bohemia.txt — The Execution (0.127)

## q5_blue_carbuncle_thief (answer) — NOT OK

**Question:** Who actually stole the Blue Carbuncle, and who was wrongly suspected of the theft?

**Answer:** I don't know based on the provided documents.

Abstained: the model found no answer in the excerpts (best retrieved score 0.651).

**Retrieved (best first):**
- 03_blue_carbuncle.txt — The Theft at the Cosmopolitan (0.651)
- 03_blue_carbuncle.txt — The Theft at the Cosmopolitan (0.605)
- 03_blue_carbuncle.txt — The Carbuncle (0.599)
- 03_blue_carbuncle.txt — Holmes Lets Him Go (0.513)
- 03_blue_carbuncle.txt — The Hat and the Goose (0.477)

## q6_engineers_thumb_escape (answer) — NOT OK

**Question:** How did Victor Hatherley escape the trap in the press room, and how did Holmes work out where the house was?

**Answer:** I don't know based on the provided documents.

Abstained: the model found no answer in the excerpts (best retrieved score 0.553).

**Retrieved (best first):**
- 05_scandal_in_bohemia.txt — Holmes Disguises Himself (0.553)
- 01_red_headed_league.txt — The Capture (0.544)
- 05_scandal_in_bohemia.txt — The Smoke and Fire Plan (0.541)
- 04_engineers_thumb.txt — Victor Hatherley, Hydraulic Engineer (0.54)
- 05_scandal_in_bohemia.txt — The Execution (0.532)

## q7_abstain_mycroft (abstain) — OK

**Question:** Who is Mycroft Holmes, and what position does he hold in the British government?

**Answer:** I don't know based on the provided documents.

Abstained: the best score was below the threshold (best retrieved score 0.470).

**Retrieved (best first):**
- 01_red_headed_league.txt — The Identity of the Assistant (0.47)
- 05_scandal_in_bohemia.txt — Holmes Disguises Himself (0.429)
- 05_scandal_in_bohemia.txt — The Cipher Note (0.393)
- 05_scandal_in_bohemia.txt — Holmes Disguises Himself (0.392)
- 05_scandal_in_bohemia.txt — The Cipher Note (0.381)
