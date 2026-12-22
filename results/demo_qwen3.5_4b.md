# Plain RAG vs agent (qwen3.5:4b)

## Recall

| Question | Plain RAG (top 5) | Plain RAG (top 10) | Agent | Agent rounds |
|---|---|---|---|---|
| 1. Single fact | 1/1 | 1/1 | 1/1 | 5 |
| 2. Section-specific | 1/1 | 1/1 | 1/1 | 3 |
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

The reformulated COIP guidance law is approximately 1.8 times faster than the original version, based on simulation trials over 100 runs. In general, this speedup matters because modern embedded systems often lack powerful processors, requiring efficient algorithms for real-time decision making in pursuit-evasion scenarios. The paper explains that the original law relies heavily on trigonometric functions which are computationally expensive, whereas the reformulated version replaces these with basic operations like addition and multiplication. Specifically, simulations on an Intel Skylake CPU showed the original law took around 258 clock cycles while the new one required only 143 cycles. This reduction in computational load allows for faster execution times, making the guidance law more suitable for deployment in remote or mobile systems where processing power is limited [mohanan_2019, Section VII-A].

### Agent (recall 1/1)

```
STEP 1   available: find_papers
  -> find_papers(query='reformulated COIP guidance law faster original')
     found mohanan_2019, mohanan_2020, shima_2013

STEP 2   available: find_papers, list_sections, search_chunks
  -> search_chunks(query='reformulated COIP guidance law faster than original', paper_id='mohanan_2019')
     found mohanan_2019/VII-A/0, mohanan_2019/VI/1, mohanan_2019/I/3

STEP 3   available: find_papers, list_sections, search_chunks, expand_context
  -> expand_context(chunk_id='mohanan_2019/VII-A/0')
     found mohanan_2019/VI/4, mohanan_2019/VII-A/0, mohanan_2019/VII-A/1

STEP 4   available: find_papers, list_sections, search_chunks, expand_context
  -> expand_context(chunk_id='mohanan_2019/VII-A/1')
     found mohanan_2019/VII-A/0, mohanan_2019/VII-A/1, mohanan_2019/VII-A/2

STEP 5   available: find_papers, list_sections, search_chunks, expand_context
  -> expand_context(chunk_id='mohanan_2019/VII-A/2')
     found mohanan_2019/VII-A/1, mohanan_2019/VII-A/2, mohanan_2019/VII-A/3

ANSWERING from 7 of 7 passages found
```

The reformulated COIP guidance law is approximately 1.8 times faster than the original version when implemented on standard hardware.

In general, this speedup matters because modern autonomous agents often run on resource-constrained embedded systems where processing power and battery life are limited. The paper explains that the original law requires complex trigonometric functions like sine and cosine, which are computationally expensive to calculate from scratch using math libraries. To fix this, the authors reformulated the guidance law so it only relies on basic operations: addition, multiplication, division, and square roots. They further optimized this by pre-calculating certain values into lookup tables, avoiding repeated calculations during real-time control loops.

Specifically, the original implementation took an average of 258 clock cycles per step, while the reformulated version dropped to just 143 clock cycles. This reduction was achieved because the new method avoids expensive trigonometric evaluations by expressing angles and magnitudes using simpler algebraic relationships derived from geometric rules like the cosine rule. The authors also noted that since sensor data is updated frequently, some intermediate values can be reused across steps rather than recalculated, further reducing overhead.

This improvement allows the guidance law to run more efficiently on mobile robots or drones without sacrificing performance, making it suitable for real-time autonomous pursuit-evasion scenarios where delays could lead to mission failure.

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

The paper lists four original contributions focused on creating a real-time, autonomous solution for Target Area Protection. First, it developed a new algorithm to compute an optimal guidance law suitable for real-time use on fully autonomous systems. Second, it created a lookup table strategy for this law that minimizes memory usage while enabling faster implementation. Third, it provided experimental verification of these methods using mobile robots in a test bed. Finally, it proved two mathematical lemmas and theorems defining the optimal pursuer strategy when the target is within the evader's dominance region. These contributions collectively enable the practical deployment of an autonomous interception solution by solving specific computational and implementation challenges. In general, this work bridges the gap between theoretical game theory and practical robotics by ensuring that complex optimal strategies can be executed quickly on physical machines without excessive memory overhead.

### Agent (recall 1/1)

```
STEP 1   available: find_papers
  -> find_papers(query='real-time autonomous target area protection')
     found mohanan_2019, lee_2024, mohanan_2020

STEP 2   available: find_papers, list_sections, search_chunks
  -> list_sections(paper_id='mohanan_2019')
     15 sections

STEP 3   available: find_papers, list_sections, search_chunks
  -> search_chunks(query='original contributions', paper_id='mohanan_2019', section_id='V-B')
     found mohanan_2019/V-B/0

ANSWERING from 1 of 1 passages found
```

The paper lists four main original contributions focused on creating a real-time algorithm for optimal control of interception probability (COIP) to protect target areas autonomously. First, it introduces a new algorithm specifically designed for real-time implementation on fully autonomous systems. Second, it proposes a lookup table strategy that minimizes memory usage while enabling even faster execution. Third, the authors provide experimental verification by testing their solution on mobile robots in a physical test bed. Finally, they derive two mathematical proofs (Lemma 1 and Theorem 1) that define the optimal pursuit strategy when the target is located within the evader's dominance region. These contributions collectively enable the practical deployment of an autonomous solution for the Target Game Problem by addressing computational speed, memory constraints, empirical validation, and theoretical optimality. In general, this work matters because it bridges the gap between abstract game theory and physical robotics, ensuring that complex pursuit-evasion strategies can actually run on real hardware without lag or excessive resource usage.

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

The provided passages do not contain information about "target guarding with noise-corrupted measurements," so a comparison across all three topics is impossible based on these texts. Regarding the two available papers, Hexner (1979) describes a differential game where Player 1 knows the exact location of a target point while Player 2 only has a probability distribution for it; both players aim to minimize terminal miss distance using optimal strategies derived from a zero-sum framework. In contrast, Shima (2013) discusses missile guidance laws where the system does not need to know the opponent's specific strategy beforehand, but instead relies on an estimate of target maneuvers and time-to-go to guarantee capture regions. The key difference is that Hexner focuses on solving for optimal strategies under asymmetric information about a static point, whereas Shima emphasizes using dynamic estimates and maneuvering to improve observability when tracking moving targets with limited sensor data like bearings-only measurements.

### Agent (recall 2/3)

```
STEP 1   available: find_papers
  -> find_papers(query='differential game incomplete information players knowledge')
     found hexner_1979, bakolas_2021, shima_2013

STEP 2   available: find_papers, list_sections, search_chunks
  -> search_chunks(query='what the players are assumed to know information state knowledge assumptions', paper_id='hexner_1979')
     found hexner_1979/6/0, hexner_1979/5/0, hexner_1979/1/3

STEP 3   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(query='what the players are assumed to know information state knowledge assumptions', paper_id='bakolas_2021')
     found bakolas_2021/Abstract/0, bakolas_2021/III/7, bakolas_2021/I/1

STEP 4   available: find_papers, list_sections, search_chunks, expand_context
  -> search_chunks(query='what the players are assumed to know information state knowledge assumptions', paper_id='shima_2013')
     found shima_2013/II-A/0, shima_2013/I/1, shima_2013/III-A/0

STEP 5   available: find_papers, list_sections, search_chunks, expand_context
  -> list_sections(paper_id='hexner_1979')
     8 sections

STEP 6   available: find_papers, list_sections, search_chunks, expand_context
  -> list_sections(paper_id='bakolas_2021')
     9 sections

ANSWERING from 9 of 9 passages found
```

In the differential game of incomplete information, Player 1 knows the exact value of a critical parameter while Player 2 only possesses a probability distribution for it. In contrast, missile guidance with bearings-only measurements assumes that range is unobservable because the target lies on a collision course, forcing the system to maneuver away from this triangle to estimate time-to-go and relative distance. Finally, target guarding with noise-corrupted measurements relies on Isaacs' method to define barrier surfaces that separate winning regions for defenders and attackers without explicitly detailing specific sensor noise models in the provided text.

The first paper highlights a scenario where information asymmetry is inherent: one player has perfect knowledge of a hidden point while the other must infer it probabilistically, leading to strategies where both players eventually converge on the true value after a certain time. The second paper addresses a practical engineering challenge where sensors cannot measure distance directly; here, the game structure depends on dynamic maneuvers to create observable features for estimation, noting that poor range estimates degrade performance. The third paper focuses on geometric boundaries rather than sensor limitations, using mathematical barriers to determine who wins based on initial positions and speeds.

In general, these works illustrate how pursuit-evasion problems shift from abstract differential games with hidden parameters to practical applications involving sensor constraints like bearings-only data or noisy measurements, all aiming to define optimal strategies for capture or evasion.
