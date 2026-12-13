# Round 2: clean the data and confirm the best classifier

Selection metric throughout: validation macro F1. Test macro F1 with 95% CI from 1,000 bootstrap resamples over test speakers; improvements judged by paired-bootstrap CIs (same resampled speakers). Split/filters exactly as round 1 (`diagnostics/split.json`, `prepared_30k.parquet`); CLEAN only drops rows.

## A. Function codes decoded

| code | left | right | speakers | median chars | classification | justification |
|---|---|---|---|---|---|---|
| `Mit-M` | 4852 | 9061 | 198 | 1563 | member speech | substantive debate speeches, both labels, median ~1.5k chars |
| `Mit-F` | 5925 | 945 | 91 | 2054 | member speech | substantive debate speeches, median ~2k chars |
| `*` | 2057 | 1976 | 226 | 2063 | member speech | substantive policy speeches, balanced labels, median ~2k chars |
| `(empty)` | 1428 | 1401 | 105 | 1901 | member speech | substantive policy speeches, balanced labels, median ~1.9k chars |
| `P-M` | 315 | 584 | 15 | 202 | presidency/procedural | median ~200 chars; vote announcements, session procedure |
| `BR-M` | 0 | 744 | 2 | 1336 | government | Federal Council member speaking for the Bundesrat |
| `P-F` | 284 | 0 | 3 | 138 | presidency/procedural | median ~140 chars; vote/session announcements |
| `BR-F` | 0 | 122 | 1 | 1600 | government | Federal Council member speaking for the Bundesrat |
| `1VP-M` | 25 | 67 | 6 | 133 | presidency/procedural | median ~130 chars; withdrawals, votes, results announced |
| `B` | 62 | 26 | 20 | 1700 | member speech | substantive debate speeches (median ~1.7k chars), both labels; openings are ordinary member interventions |
| `BPR-M` | 0 | 45 | 1 | 1258 | government | Bundespräsident (Federal Council member), substantive BR statements |
| `1VP-F` | 36 | 0 | 3 | 112 | presidency/procedural | median ~110 chars; withdrawals and procedural notes |
| `VPBR-M` | 0 | 24 | 1 | 2341 | government | Vizepräsident des Bundesrates; speaks as head of department (VBS) |
| `2VP-M` | 12 | 2 | 3 | 107 | presidency/procedural | median ~110 chars; faction position announcements |
| `MIT-M` | 2 | 3 | 5 | 1108 | member speech | uppercase variant of Mit-M; substantive speeches |
| `2VP-F` | 1 | 0 | 1 | 3548 | presidency/procedural | single row; code pattern is 2nd vice-presidency |
| `MIT-F` | 1 | 0 | 1 | 2921 | member speech | uppercase variant of Mit-F; substantive speech |

No code corresponds to commission rapporteur (that role appears in speech text, not in `Function`). Two openings per code are in the appendix; all five per code are in `function_openings.json`.

## B. CLEAN dataset (drop government + presidency codes)

Dropped codes: 1VP-F, 1VP-M, 2VP-F, 2VP-M, BPR-M, BR-F, BR-M, P-F, P-M, VPBR-M. Kept: Mit-M/Mit-F/MIT-M/MIT-F, `*`, empty, B (step A shows ordinary member speeches).

| split | full | kept | dropped (L/R) | kept L/R | speakers full→clean |
|---|---|---|---|---|---|
| train_idx | 21000 | 20009 | 991 (113/878) | 10383/9626 | 209→207 |
| val_idx | 4500 | 3879 | 621 (288/333) | 1965/1914 | 46→45 |
| test_idx | 4500 | 3851 | 649 (272/377) | 1979/1872 | 39→39 |

No split loses a whole class. Total dropped 2,261/30,000 (7.5%).

## C. Tuned baselines (FULL vs CLEAN)

C grids extended ×3.16 while the optimum was at an edge; all chosen C below are interior (see `results_*.json` traces).

| model | cond | chosen C | val F1 | test F1 [CI] | speaker acc |
|---|---|---|---|---|---|
| TF-IDF word(1,2) | FULL | 316.23 | 0.693 | 0.648 [0.567, 0.718] | 0.923 |
| TF-IDF word(1,3) | FULL | 100 | 0.686 | 0.642 [0.564, 0.712] | 0.897 |
| TF-IDF char_wb(3,5) | FULL | 3 | 0.679 | 0.637 [0.566, 0.697] | 0.897 |
| TF-IDF word+char | FULL | 1 | 0.694 | 0.642 [0.562, 0.709] | 0.872 |
| Embeddings LR | FULL | 0.003 | 0.579 | 0.549 [0.488, 0.581] | 0.769 |
| TF-IDF word(1,2) | CLEAN | 1000.014129 | 0.724 | 0.680 [0.616, 0.721] | 0.949 |
| TF-IDF word(1,3) | CLEAN | 30 | 0.723 | 0.686 [0.622, 0.724] | 0.923 |
| TF-IDF char_wb(3,5) | CLEAN | 3 | 0.702 | 0.682 [0.625, 0.716] | 0.923 |
| TF-IDF word+char | CLEAN | 10 | 0.722 | 0.689 [0.624, 0.729] | 0.949 |
| Embeddings LR | CLEAN | 0.001 | 0.590 | 0.559 [0.512, 0.588] | 0.795 |

## D. Leakage check (best word = word12, best char = char, on CLEAN)

Ablated word12: val 0.713, test 0.672 (non-ablated C): test 0.680; paired diff -0.008 CI [-0.019291221834930962, 0.006384700861786177].
Ablated char: val 0.694, test 0.664 (non-ablated: 0.682); paired diff -0.018 CI [-0.03192573617714836, -0.0074152581589184315].
Ablation = all non-substantive tagged top features + all 629 member surnames (from `member_party_history_2000_2025_de.parquet`; the cleaned parquet has no speaker-name columns) removed from the text. Caveat: sklearn ignores `stop_words` for char_wb, so the char ablation is applied at text level only (parent words removed).

**word12 top right:** frau (+36.2; form of address/role), auffassung (+28.8; substantive policy vocabulary), abzulehnen (+26.7; substantive policy vocabulary), usw (+24.6; substantive policy vocabulary), volk (+23.1; substantive policy vocabulary), entsprechend (+23.1; substantive policy vocabulary), somit (+23.0; substantive policy vocabulary), natürlich (+22.8; substantive policy vocabulary), letztendlich (+22.2; substantive policy vocabulary), letztlich (+22.0; substantive policy vocabulary), linken (+20.8; party/group name or abbreviation), der auffassung (+18.8; substantive policy vocabulary), fetz (+18.7; person name), auffassung dass (+18.5; substantive policy vocabulary), herr bundesrat (+18.4; form of address/role), glättli (+18.2; person name), hier (+18.0; substantive policy vocabulary), land (+18.0; substantive policy vocabulary), kollege (+17.7; form of address/role), zu unterstützen (+17.3; substantive policy vocabulary), man (+17.1; substantive policy vocabulary), ebenfalls (+17.0; substantive policy vocabulary), unserem land (+17.0; substantive policy vocabulary), partei fraktion (+16.8; party/group name or abbreviation), neuen (+16.7; substantive policy vocabulary), bürger (+16.7; substantive policy vocabulary), darum (+16.3; substantive policy vocabulary), meines (+16.3; substantive policy vocabulary), nicht sein (+16.2; substantive policy vocabulary), unternehmer (+16.1; substantive policy vocabulary), gleichen (+16.0; substantive policy vocabulary), schauen sie (+15.8; form of address/role), initianten (+15.8; substantive policy vocabulary), doch nicht (+15.7; substantive policy vocabulary), rechsteiner (+15.5; person name), wieder (+15.5; substantive policy vocabulary), entwicklungshilfe (+15.4; substantive policy vocabulary), geschätzte kollegin (+15.3; form of address/role), asylbewerber (+15.2; substantive policy vocabulary), linke (+15.2; party/group name or abbreviation), sie die (+15.1; substantive policy vocabulary), unserem (+15.1; substantive policy vocabulary), schweizervolk (+14.9; substantive policy vocabulary), zuwanderung (+14.9; substantive policy vocabulary), ich danke (+14.7; substantive policy vocabulary), ist doch (+14.7; substantive policy vocabulary), lediglich (+14.7; substantive policy vocabulary), berücksichtigt (+14.7; substantive policy vocabulary), dabei (+14.6; substantive policy vocabulary), bag (+14.6; substantive policy vocabulary)

**word12 top left:** grünen (-78.1; party/group name or abbreviation), wir grünen (-45.2; party/group name or abbreviation), grüne (-43.7; party/group name or abbreviation), grüne fraktion (-36.9; party/group name or abbreviation), die grüne (-36.4; party/group name or abbreviation), deshalb (-32.0; substantive policy vocabulary), dementsprechend (-31.3; substantive policy vocabulary), menschen (-30.6; substantive policy vocabulary), der grünen (-26.3; party/group name or abbreviation), gewissermassen (-25.0; substantive policy vocabulary), die grünen (-24.6; party/group name or abbreviation), minderheitsantrag (-22.1; substantive policy vocabulary), deswegen (-21.0; substantive policy vocabulary), konsumentinnen (-20.7; substantive policy vocabulary), geschichte (-19.3; substantive policy vocabulary), konsumentinnen und (-18.9; substantive policy vocabulary), nämlich (-18.6; substantive policy vocabulary), sagen (-18.5; substantive policy vocabulary), sondern (-18.4; substantive policy vocabulary), und konsumenten (-18.2; substantive policy vocabulary), grünen fraktion (-18.1; party/group name or abbreviation), noch einmal (-18.1; substantive policy vocabulary), zwar (-17.8; substantive policy vocabulary), machen (-17.7; substantive policy vocabulary), sie deshalb (-17.6; substantive policy vocabulary), bloss (-17.3; substantive policy vocabulary), herr (-17.3; form of address/role), ein bisschen (-17.3; substantive policy vocabulary), vorhin (-17.1; substantive policy vocabulary), wichtig (-16.9; substantive policy vocabulary), ubs (-16.9; substantive policy vocabulary), bisschen (-16.8; substantive policy vocabulary), besonders (-16.6; substantive policy vocabulary), bedeutet (-16.5; substantive policy vocabulary), vielen dank (-16.3; substantive policy vocabulary), energien (-16.3; substantive policy vocabulary), stamm (-16.2; person name), wir werden (-16.1; substantive policy vocabulary), wieso (-15.9; substantive policy vocabulary), erinnern (-15.8; substantive policy vocabulary), bürgerinnen (-15.7; substantive policy vocabulary), weil (-15.5; substantive policy vocabulary), das heisst (-15.5; substantive policy vocabulary), argument (-15.4; substantive policy vocabulary), finde (-15.3; substantive policy vocabulary), diskutieren (-15.3; substantive policy vocabulary), braucht (-15.3; substantive policy vocabulary), dass (-15.1; substantive policy vocabulary), zentral (-15.1; substantive policy vocabulary), genau (-15.0; substantive policy vocabulary)

**char top right:** rau  (+4.2; form of address/role), frau  (+4.2; form of address/role), lk  (+3.3; substantive policy vocabulary), volk  (+3.3; party/group name or abbreviation), olk  (+3.3; party/group name or abbreviation), linke (+2.9; party/group name or abbreviation), link (+2.8; party/group name or abbreviation),  man  (+2.8; substantive policy vocabulary), man  (+2.8; substantive policy vocabulary),  link (+2.7; party/group name or abbreviation), inke (+2.7; party/group name or abbreviation), ffass (+2.6; substantive policy vocabulary), uffas (+2.6; substantive policy vocabulary), ffas (+2.6; substantive policy vocabulary), ke  (+2.5; substantive policy vocabulary), srat, (+2.5; form of address/role), arum  (+2.4; substantive policy vocabulary),  lin (+2.4; party/group name or abbreviation), uffa (+2.4; substantive policy vocabulary), auffa (+2.3; substantive policy vocabulary),  frau (+2.3; form of address/role), rum  (+2.2; substantive policy vocabulary), frau (+2.2; form of address/role), au  (+2.2; substantive policy vocabulary),  man (+2.1; substantive policy vocabulary), doch  (+2.1; substantive policy vocabulary), land  (+2.1; person name),  auff (+2.1; substantive policy vocabulary), uff (+2.1; substantive policy vocabulary), hier (+2.1; substantive policy vocabulary),  hier (+2.1; substantive policy vocabulary), ehmer (+2.1; substantive policy vocabulary), unden (+2.1; substantive policy vocabulary),  usw (+2.1; substantive policy vocabulary), sw. (+2.1; substantive policy vocabulary),  usw. (+2.1; substantive policy vocabulary), usw. (+2.1; substantive policy vocabulary),  hie (+2.0; substantive policy vocabulary),  eu  (+2.0; substantive policy vocabulary), ffa (+2.0; substantive policy vocabulary), auff (+2.0; substantive policy vocabulary),  hi (+2.0; substantive policy vocabulary), inken (+2.0; party/group name or abbreviation), egin  (+1.9; substantive policy vocabulary), geben (+1.9; substantive policy vocabulary), send (+1.9; substantive policy vocabulary),  fet (+1.9; substantive policy vocabulary), ztend (+1.9; substantive policy vocabulary), tendl (+1.9; substantive policy vocabulary), fetz (+1.9; person name)

**char top left:** innen (-6.7; substantive policy vocabulary), rüne (-5.6; party/group name or abbreviation), grüne (-5.6; party/group name or abbreviation), üne (-5.5; party/group name or abbreviation), inne (-4.5; substantive policy vocabulary), ünen (-4.5; party/group name or abbreviation), ünen  (-4.5; party/group name or abbreviation), rünen (-4.4; party/group name or abbreviation), rinne (-4.4; substantive policy vocabulary), rinn (-4.4; substantive policy vocabulary), erin (-4.1; substantive policy vocabulary), erinn (-4.1; substantive policy vocabulary), tinne (-3.8; substantive policy vocabulary), tinn (-3.8; substantive policy vocabulary), inn (-3.6; party/group name or abbreviation),  grün (-3.5; party/group name or abbreviation),  grü (-3.4; party/group name or abbreviation), nnen  (-3.1; substantive policy vocabulary), demen (-3.1; substantive policy vocabulary),  deme (-3.1; substantive policy vocabulary), fraue (-3.0; substantive policy vocabulary), deme (-3.0; substantive policy vocabulary), rüne  (-3.0; party/group name or abbreviation), rin (-2.9; substantive policy vocabulary), üne  (-2.8; party/group name or abbreviation), grü (-2.7; party/group name or abbreviation), ntinn (-2.6; substantive policy vocabulary), nerin (-2.5; substantive policy vocabulary), grün (-2.5; party/group name or abbreviation), tin (-2.5; substantive policy vocabulary), rün (-2.4; party/group name or abbreviation), neri (-2.4; substantive policy vocabulary), nnen (-2.3; substantive policy vocabulary), ments (-2.3; substantive policy vocabulary),  mens (-2.3; substantive policy vocabulary), mensc (-2.2; substantive policy vocabulary), raue (-2.1; substantive policy vocabulary), serma (-2.1; substantive policy vocabulary),  wic (-2.1; substantive policy vocabulary),  wich (-2.1; substantive policy vocabulary), rauen (-2.0; substantive policy vocabulary),  men (-2.0; substantive policy vocabulary), rr  (-2.0; substantive policy vocabulary), err  (-2.0; form of address/role), herr  (-2.0; form of address/role), sserm (-2.0; substantive policy vocabulary),  z.  (-2.0; substantive policy vocabulary),  z. (-2.0; substantive policy vocabulary), isst, (-2.0; substantive policy vocabulary), serm (-2.0; substantive policy vocabulary)

## E. Fusion on CLEAN (vs ablated TF-IDF)

Ablated TF-IDF (word12) test F1 0.672.
Late fusion w=0.9 (tfidf weight): val 0.715, test 0.673; paired diff vs ablated TF-IDF +0.001 CI [-0.0006652790606950231, 0.003348067226458697] → no improvement (CI includes 0).
Early fusion alpha=0.1 C=316.23: val 0.706, test 0.668.
Early fusion alpha=0.3 C=316.23: val 0.707, test 0.670.
Early fusion alpha=1.0 C=316.23: val 0.709, test 0.666; paired diff vs ablated -0.006 CI [-0.01919806198380864, 0.003219606512609429] → no improvement.
Early fusion alpha=3.0 C=10: val 0.695, test 0.663.

## F. Speaker-level curves (CLEAN)

| model | k=1 | k=5 | k=10 | k=25 | k=all |
|---|---|---|---|---|---|
| ablated_tfidf_word12 | 0.769 | 0.795 | 0.923 | 0.949 | 0.923 |
| emb_lr | 0.667 | 0.692 | 0.769 | 0.872 | 0.795 |
| best_fusion_late | 0.769 | 0.795 | 0.923 | 0.949 | 0.923 |
CLEAN__word12_ablated: speaker-level accuracy 0.923 CI [0.8461538461538461, 1.0].
CLEAN__emb: speaker-level accuracy 0.795 CI [0.6666666666666666, 0.8980769230769226].
Best fusion (late): speaker-level accuracy 0.923 CI [0.8461538461538461, 1.0].

## Bottom line

- Honest speech-level macro F1 with the frozen embedder (embeddings LR, CLEAN): **0.559**.
- Honest speech-level macro F1 with the best text model (ablated TF-IDF word, CLEAN): **0.672** (non-ablated best TF-IDF on CLEAN: 0.689).
- Fusion helps: **no** (late diff +0.001 CI [-0.0006652790606950231, 0.003348067226458697]; early diff -0.006 CI [-0.01919806198380864, 0.003219606512609429]).
- Speaker-level accuracy (ablated TF-IDF, mean P(right) per speaker): **0.923**.
- Recommended production setup: TF-IDF (word 1–2 grams, or word+char) logistic regression on scrubbed speeches with government/presidency (`Function`) speeches removed, evaluated speaker-grouped; drop the frozen-embedder features (or use them only as a minor late-fusion component).

## Appendix — Function openings (2 per code, 200 chars; all 5 in `function_openings.json`)

- ``: 'Es geht um die Motion der Kommissionsmehrheit, die den Bundesrat auffordert, schon bis Mitte 2003 eine Botschaft zur Unternehmenssteuerrefor' / 'Ich schlage Ihnen eine Revision des Waffengesetzes vor, obwohl es noch nicht einmal zwei Jahre alt ist. Ich kann heute auf drei Arten zu ein'
- `*`: 'Ich berichte Ihnen von der Arbeit Ihrer Kommission für Wissenschaft, Bildung und Kultur zum Hundegesetz, bei dem wir im Differenzbereinigung' / 'Zuerst zur Minderheit Moret: Es ist klar, dass das Gesetz präventive Wirkung hat. Wir gehen davon aus, dass ein Mitglied des Bundesrates der'
- `1VP-F`: 'Das Postulat wurde von Herrn Giezendanner zurückgezogen. Zurückgezogen - Retiré' / 'Herr Joder hat seine Motion zurückgezogen, weil zwischenzeitlich einer gleichlautenden parlamentarischen Initiative Folge gegeben wurde. Zur'
- `1VP-M`: 'Der Bundesrat beantragt die Annahme der Motion.' / 'Wir stimmen über den Nichteintretensantrag der Minderheit Brunner Toni ab.'
- `2VP-F`: 'Diese Abstimmung gilt auch für die Artikel 211 bis 215. Art. 211-215 Antrag der Mehrheit Zustimmung zum Beschluss des Ständerates Antrag der'
- `2VP-M`: 'Die CVP-Fraktion teilt mit, dass sie den Antrag der Minderheit unterstützt.' / 'Die FDP-Fraktion teilt mit, dass sie den Antrag der Kommission unterstützt und auf das Wort verzichtet. Die SP-Fraktion unterstützt den Antr'
- `B`: 'Herr Waber hat schon viele Möglichkeiten gehabt, sich zu äussern. Ich habe es vorhin gesagt, Herr Schmied: Dass man schriftlich begründet, m' / 'Der Motionär verlangt, dass der ortsunabhängige Zugriff mit unseren PC auf die Datenwelt möglich sein soll, und zwar überall. An diesem Beis'
- `BPR-M`: '1. Es ist mir neu, dass Teile der Gesetzessammlung, die publiziert werden können, geheim sind. Bei jenen, die nicht publiziert werden können' / 'Herr Lang, ich sehe, Sie haben den Guide exakt studiert. Ich muss Ihnen sagen, dass ich bei der Durchsicht dieses Exemplars nicht diesen Ein'
- `BR-F`: 'Der Bundesrat hat sich entschieden, dem Parlament nur eine Botschaft, jedoch zwei Genehmigungsbeschlüsse vorzulegen. Dies unterstreicht eine' / 'Nur eine Bestätigung in Bezug auf Artikel 8 Absatz 3: Wie der Kommissionssprecher jetzt gesagt hat, ist es selbstverständlich, dass hier das'
- `BR-M`: 'Worum geht es bei der Kinderrechtskonvention im Falle einer Wegweisung? Um wie viele Personen geht es hier, und was sind das für Leute? 2006' / 'Für mich ist es ein Erlebnis, dieser Diskussion hier zu folgen. Ich danke allen, dem Kommissionspräsidenten, der Kommission, aber auch allen'
- `MIT-F`: 'Eine der häufigsten Antworten, die eine Parlamentarierin oder ein Parlamentarier auf einen Vorstoss erhält, lautet: "Jetzt haben wir doch ge'
- `MIT-M`: 'Nein, aber ich glaube, man kann nicht mehr von 95 Prozent falschen Flüchtlingen sprechen.' / 'Wir haben heute das Entlastungsprogramm zu beraten, was wahrscheinlich bis am Nachmittag dauern wird. Am Schluss haben wir die Differenzbere'
- `Mit-F`: 'Sehr geehrter Herr Kollege Vitali, Sie argumentieren, Sie wollten kein Präjudiz schaffen. Erinnern Sie sich daran, dass zum Beispiel ein Nac' / 'Herr Bundesrat, nach den doch recht vagen Antworten auf die Interpellationen habe ich eine konkrete Frage an Sie betreffend die Interpellati'
- `Mit-M`: 'Zum ersten Mal kam ich mit dieser Problematik in Kontakt, als ich im Bericht "40 Jahre EMRK-Beitritt der Schweiz: Erfahrungen und Perspektiv' / 'Es war für uns etwas schwierig, das einzuordnen, weil Artikel 32 ja nicht Bestandteil der ganzen Vorlage war. Gleichwohl scheint mir schon ü'
- `P-F`: 'Die BDP-Fraktion teilt mit, dass sie den Antrag der Mehrheit unterstützt.' / 'Ich begrüsse Sie ganz herzlich zur Sommersession. Es wartet in dieser Session ein besonders stark befrachtetes Programm auf uns, und wir sta'
- `P-M`: 'Die Mehrheit hält an ihrem Antrag fest, das Postulat abzulehnen. Abstimmung - Vote Für Annahme des Postulates .... 84 Stimmen Dagegen .... 6' / 'Die folgende Abstimmung findet mit Namensaufruf statt. Ich bitte um Ruhe im Saal, damit die Generalsekretärin, Frau Wallimann-Bornatico, die'
- `VPBR-M`: 'Beim Drohneneinsatz vom 6. Januar dieses Jahres ging es um die praktische Schulung des Nachteinsatzes, mit dem Ziel, ein zufällig erfasstes,' / 'In diesem Projekt ist etwas viel "Störfeuer" - gestatten Sie mir als Vorsteher des VBS diesen Ausdruck. Denn es gibt ganz verschiedene Inter'

## Reproduction

```fish
uv run python diagnostics/round2/decode_function.py
uv run python diagnostics/round2/build_clean.py
uv run python diagnostics/round2/run_tuned.py --model emb
uv run python diagnostics/round2/run_tuned.py --model word12
uv run python diagnostics/round2/run_tuned.py --model word13
uv run python diagnostics/round2/run_tuned.py --model char
uv run python diagnostics/round2/run_tuned.py --model wordchar
uv run python diagnostics/round2/leakage.py
uv run python diagnostics/round2/fusion.py
uv run python diagnostics/round2/fusion.py --alpha 0.1
uv run python diagnostics/round2/fusion.py --alpha 0.3
uv run python diagnostics/round2/fusion.py --alpha 1
uv run python diagnostics/round2/fusion.py --alpha 3
uv run python diagnostics/round2/speaker_final.py
uv run python diagnostics/round2/make_report.py
```
