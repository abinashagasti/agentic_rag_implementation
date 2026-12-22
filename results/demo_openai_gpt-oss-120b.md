# Plain RAG vs agent (openai/gpt-oss-120b)

## Recall

| Question | Plain RAG (top 5) | Plain RAG (top 10) | Agent | Agent rounds |
|---|---|---|---|---|
| 1. Single fact | 1/1 | 1/1 | 1/1 | 3 |
| 2. Section-specific | 1/1 | 1/1 | 0/1 | 6 |
| 3. Cross-paper comparison | 2/3 | 2/3 | 2/3 | 6 |

## 1. Single fact

**How much faster is the reformulated COIP guidance law than the original one?**

### Plain RAG (recall 1/1)

```
0.73  mohanan_2019/VII-A/0
0.71  mohanan_2019/VII-A/3
0.69  mohanan_2019/VII-A/2
0.69  mohanan_2019/VI/1
0.68  mohanan_2019/I/3
```

The reformulated COIP guidance law runs roughly 1.8 times faster than the original COIP law.  

In the performance tests the authors measured the computational cost of each implementation on an Intel Skylake i7‑6700. The original formulation required about 258 clock cycles per guidance update, while the reformulated version needed only about 143 clock cycles. When they timed the algorithms over 100 trials in MATLAB, the new algorithm was about 1.8 times quicker than the original, and a lookup‑table version was even faster (about 6.7 times)【mohanan_2019, Section VII-A】. This speedup matters because pursuit‑evasion guidance laws must run on embedded or mobile platforms with limited processing power; reducing the number of expensive operations (like divisions and square‑roots) allows the pursuer to compute commands in real time, improving responsiveness and overall mission performance.

### Agent (recall 1/1)

```
STEP 1   available: find_papers
  -> find_papers(query='COIP guidance law reformulated')
     found mohanan_2019, mohanan_2020, shima_2013

STEP 2   available: find_papers, list_sections, search_chunks
  -> search_chunks(paper_id='mohanan_2019', query='reformulated COIP guidance law faster')
     found mohanan_2019/VII-A/0, mohanan_2019/VI/1, mohanan_2019/I/3

STEP 3   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='mohanan_2019', query='speed', section_id='VII-A')
     found mohanan_2019/VII-A/1, mohanan_2019/VII-A/3, mohanan_2019/VII-A/0

ANSWERING from 5 of 5 passages found
```

The reformulated COIP guidance law runs roughly 1.8 times faster than the original COIP law.  

In the performance tests the authors measured the original implementation to require about 258 clock cycles per guidance update, while the reformulated version needs only about 143 clock cycles. This reduction corresponds to a speed‑up factor of 258 / 143 ≈ 1.8, as reported from the MATLAB timing experiments on 100 trials【mohanan_2019, Section VII-A】.  

In other words, the new formulation cuts the computational load by almost half, which matters for real‑time pursuit‑evasion tasks on embedded or mobile platforms where processing power and energy are limited. By using only basic arithmetic operations (addition, multiplication, division, square‑root) and avoiding repeated evaluations of intermediate terms, the reformulated law achieves this significant reduction in execution time, enabling faster response and lower latency in autonomous guidance.

## 2. Section-specific

**What original contributions are listed in the paper on real-time autonomous target area protection?**

### Plain RAG (recall 1/1)

```
0.79  mohanan_2019/V-B/0
0.78  mohanan_2019/V-A/0
0.78  mohanan_2019/I/3
0.78  mohanan_2019/VIII/1
0.77  mohanan_2019/VI/1
```

The paper lists four original contributions:  

1. A new algorithm that computes the optimal cooperative‑intercept‑in‑plane (COIP) guidance law fast enough for real‑time use on fully autonomous systems.  
2. A lookup‑table implementation of that optimal COIP law that requires very little memory and therefore runs even faster in real time.  
3. Experimental validation of the optimal COIP law on a mobile‑robot test‑bed, showing that the pursuer can autonomously intercept the evader before the target is captured.  
4. Lemma 1 and Theorem 1, which analytically characterize the pursuer’s optimal strategy when the target lies inside the evader’s dominance region.  

These items together address the three problems the authors set out to solve—finding, reformulating, and analyzing the optimal guidance law for real‑time autonomous target‑area protection—by providing a computationally efficient method, a memory‑light implementation, practical proof of concept, and a theoretical foundation for a special geometric case. [mohanan_2019, Section V-B]

### Agent (recall 0/1)

```
STEP 1   available: find_papers
  -> find_papers(query='real-time autonomous target area protection')
     found mohanan_2019, lee_2024, mohanan_2020

STEP 2   available: find_papers, list_sections, search_chunks
  -> search_chunks(paper_id='mohanan_2019', query='original contributions')
     found mohanan_2019/VI/3, mohanan_2019/VII-C/1, mohanan_2019/VII-A/0

STEP 3   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='mohanan_2019', query='contributions')
     found mohanan_2019/VI/3, mohanan_2019/VII-C/1, mohanan_2019/VI/4

STEP 4   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='mohanan_2019', query='contributions')
     found mohanan_2019/VI/3, mohanan_2019/VII-C/1, mohanan_2019/VI/4

STEP 5   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='mohanan_2019', query='"original contributions"')
     found mohanan_2019/VI/3, mohanan_2019/VI/4, mohanan_2019/VII-A/0

STEP 6   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='mohanan_2019', query='contributions')
     found mohanan_2019/VI/3, mohanan_2019/VII-C/1, mohanan_2019/VI/4

ANSWERING from 4 of 4 passages found
```

The paper’s listed original contributions are not included in the excerpts you provided, so I cannot specify them. The passages only describe how the authors reformulated the COIP guidance law, derived new expressions for the angle φP, and compared computational performance using lookup tables, but they do not contain a summary of the paper’s novel contributions.

## 3. Cross-paper comparison

**Compare what the players are assumed to know in three papers: the differential game of incomplete information, missile guidance with bearings-only measurements, and target guarding with noise-corrupted measurements.**

### Plain RAG (recall 2/3)

```
0.81  hexner_1979/6/0
0.80  hexner_1979/1/2
0.80  hexner_1979/1/3
0.80  hexner_1979/Abstract/0
0.79  shima_2013/I/1
```

The three works assume different information available to the players:  

* In the differential‑game of incomplete information (Hexner 1979) only Player 1 knows the true location of the target point O; Player 2 knows only a subjective probability distribution for that point and must infer it from observing Player 1’s motion【hexner_1979, Section 1】.  

* In the missile‑guidance bearing‑only setting (Shima 2013) the pursuer (missile) does not know the opponent’s exact maneuver or the time‑to‑go; it must rely on estimates derived from bearing‑only measurements, which are insufficient to observe range unless the missile executes deliberate maneuvers to create line‑of‑sight rotation【shima_2013, Section I】.  

* The target‑guarding with noise‑corrupted measurements paper is not covered by the provided passages, so its assumptions about what each player knows cannot be stated from the given material.  

Thus, the incomplete‑information game gives one player perfect knowledge of the target and the other only a prior; the bearing‑only guidance problem gives both players only indirect, noisy observations and requires active maneuvers to improve estimation; and the knowledge assumptions for the noisy‑measurement guarding scenario are not specified in the excerpts.

### Agent (recall 2/3)

```
STEP 1   available: find_papers
  -> find_papers(query='differential game of incomplete information')
     found hexner_1979, bakolas_2021, shima_2013

STEP 2   available: find_papers, list_sections, search_chunks
  -> search_chunks(paper_id='hexner_1979', query='what each player knows')
     found hexner_1979/4/2, hexner_1979/1/0, hexner_1979/4/3

STEP 3   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='shima_2013', query='players knowledge measurements')
     found shima_2013/II-A/0, shima_2013/Abstract/0, shima_2013/V-C/1

STEP 4   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='bakolas_2021', query='players know measurements noise')
     found bakolas_2021/I/1, bakolas_2021/Abstract/0, bakolas_2021/I/2

STEP 5   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='hexner_1979', query='information')
     found hexner_1979/6/0, hexner_1979/5/2, hexner_1979/Abstract/0

STEP 6   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(paper_id='shima_2013', query='assume')
     found shima_2013/II-A/0, shima_2013/II/0, shima_2013/II/1

ANSWERING from 10 of 14 passages found
```

The three works assume very different information available to the players.  

In the incomplete‑information differential game, Player 1 knows the exact value of a payoff parameter θ at the start, while Player 2 only knows a subjective probability distribution for θ; both otherwise share the same model of the dynamics and cost [hexner_1979, Section 1, 4, 5, 6].  

In the missile‑guidance study with bearings‑only sensors, neither the missile nor the target can directly measure range when they are on a collision course, so both must rely on a Kalman‑filter estimate of the engagement state. The quality of that estimate depends on the observability of the system, which is inferred from the eigenvalues of the filter error‑covariance matrix; thus the players’ knowledge is limited to noisy bearing measurements and whatever range information the filter can extract [shima_2013, Abstract, Section II‑A].  

The target‑defense (guarding) game assumes that both pursuer and evader receive noisy measurements of the state (position, velocity) and must act on those corrupted observations. The paper builds on Isaacs’ method and geometric barrier analysis, but it does not spell out the exact measurement model; it only states that the game is studied under “information asymmetry” and with “noise‑corrupted measurements” [bakolas_2021, Abstract].  

Thus, the incomplete‑information game distinguishes a player with private exact knowledge versus a player with only a prior; the bearings‑only guidance problem limits both sides to bearing data and filter‑derived estimates; and the target‑guarding game treats both sides as operating with noisy, imperfect state information, without a privileged player.
