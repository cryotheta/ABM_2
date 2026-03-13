# Alignment and Risk Estimation: Simulating Economic Rationality of LLMs

## Project Proposal

---

### 1. Introduction and Motivation

Large Language Models (LLMs) are increasingly deployed as autonomous decision-making agents in domains ranging from customer service to financial trading. Yet before entrusting economic decisions to these systems, a fundamental question must be answered: *do LLMs behave as rational economic agents, and when they deviate from rationality, are those deviations predictable, safe, and alignable?*

Classical economic theory assumes agents maximise a well-defined utility function — the *Homo Economicus* benchmark. Real humans deviate from this ideal in systematic, well-documented ways (prospect theory, status-quo bias, loss aversion). LLMs, however, represent a third category of economic actor: they are neither fully rational optimisers nor biological agents shaped by evolutionary heuristics. Their "preferences" emerge from pre-training corpora, reinforcement learning from human feedback (RLHF), and prompt-time context. Whether these emergent preferences produce economically rational behaviour — and what the failure modes look like — is an open and urgent question for AI alignment.

This project proposes a rigorous simulation-based framework to **quantify the economic rationality of LLM-driven agents** and **estimate the alignment risk** that arises when LLMs deviate from optimal behaviour in complex economic environments. We build on an existing agent-based model (ABM) codebase that implements a Sugarscape-class economy with Cobb-Douglas utility, Nash equilibrium effort determination, social network search, and firm dynamics at scales from 1,000 to 120 million agents. By injecting LLM-controlled agents into this calibrated economy alongside analytical (mathematically optimal) agents in a controlled **twin-study** design, we can isolate and measure the precise nature and cost of LLM economic irrationality.

---

### 2. Background and Related Work

**Agent-Based Computational Economics.** Our simulation extends the Axtell (2001) firm-dynamics model, in which agents choose effort levels and firms to join based on Cobb-Douglas preferences $U_i = (\text{Income}_i)^{\theta_i} (\omega - e_i)^{1-\theta_i}$. Agents solve a Nash equilibrium effort problem (Equation 2 from Axtell) and search for better firms through an Erdős-Rényi social network with degree $v \sim U[2,6]$. This model famously reproduces the empirical Zipf distribution of firm sizes from first principles of bounded rationality and local search.

**LLM Decision-Making.** Recent work has probed LLM rationality through isolated choice experiments — lottery tasks, ultimatum games, and auction simulations. Findings suggest that LLMs exhibit context-dependent biases: GPT-4 displays loss aversion in prospect-theory framings, while smaller models show inconsistency across semantically equivalent prompts. However, these studies test LLMs in one-shot or few-round settings. Our proposal embeds LLMs in a *persistent, multi-period economy* where decisions have compounding consequences — a far more realistic stress test of economic rationality.

**AI Alignment via Behavioural Economics.** The alignment literature has largely focused on reward hacking, goal misgeneralisation, and deceptive alignment. We contribute a complementary perspective: alignment risk as *economic misalignment* — the measurable welfare loss that arises when an LLM agent's revealed preferences diverge from the utility function it is nominally optimising. This framing connects alignment to the mature toolkit of welfare economics and mechanism design.

---

### 3. Research Questions

1. **Rationality Gap.** How large is the cumulative utility gap (Regret Index) between LLM-driven agents and their mathematically optimal twins over extended economic horizons?
2. **Behavioural Typology.** Do different LLM personas (Homo Economicus, Loyalist, Social Climber, Panic Seller, Drifter) produce systematically different patterns of economic irrationality, and do these patterns correspond to known behavioural biases?
3. **Risk Estimation.** Can we quantify an *alignment risk score* — the probability and magnitude of welfare-destroying decisions — as a function of persona, prompt design, and model scale?
4. **Macro Fragility.** At what fraction of LLM-controlled agents does a calibrated economy's emergent properties (firm size distribution, labour flow patterns) begin to break down?

---

### 4. Methodology

#### 4.1 Simulation Infrastructure

The existing codebase provides three tiers of simulation fidelity:

- **Prototype** (`model.py`): A pure-Python Sugarscape model with analytical Nash equilibrium effort, social networks, firm creation/destruction, UBI taxation, and cost-of-living mortality. Used for rapid prototyping and unit testing.
- **Research Model** (`research/research_model.py`): A Numba-JIT-compiled, structure-of-arrays implementation supporting the full Axtell production function $O = aE + bE^\beta$ with heterogeneous firm parameters. Designed for 100K–1M agent experiments on a single workstation.
- **HPC Model** (`hpc/hpc_model.py`): A fully parallel implementation targeting 120M agents with 4% monthly activation, dense neighbour arrays, and batch move resolution. Intended for cluster deployment.

#### 4.2 LLM Integration (Twin-Study Design)

The experiment follows a **matched twin-study protocol** already prototyped in `research/run_research.py`:

1. **Calibration Phase** (1,000 steps): The pure mathematical economy runs to statistical equilibrium, producing realistic firm-size distributions and wage structures.
2. **Injection Phase**: 50 agents are designated as *treatment* (LLM-controlled) and paired with 50 *control* (mathematically optimal) agents via state synchronisation — matching wealth, firm assignment, preference parameters ($\theta$), and social network neighbourhoods exactly.
3. **Observation Phase** (200+ steps): At each step, LLM agents receive a structured prompt containing their current firm's wage and size, each friend's firm wage and size, and estimated new-firm wages. An LLM (via Groq API, initially Llama-3.1-8B) returns a JSON decision with explicit reasoning. Control agents follow the analytical Nash equilibrium. All decisions, reasoning traces, wages, and firm assignments are logged to a structured CSV for analysis.

#### 4.3 Persona-Driven Prompting

Five behavioural personas modulate the LLM's system prompt, each encoding a distinct economic heuristic: pure income maximisation (Homo Economicus), stability preference (Loyalist), status seeking (Social Climber), volatility aversion (Panic Seller), and high switching cost (Drifter). These personas operationalise the alignment question: *does the LLM faithfully implement the persona it is given, and at what cost?*

#### 4.4 Metrics and Analysis

- **Regret Index**: $R_T = \sum_{t=1}^{T} \big(U_{\text{Math}}^{(i)}(t) - U_{\text{LLM}}^{(i)}(t)\big)$, summed pairwise across twin pairs. Positive values indicate LLM under-performance.
- **Stickiness (Tenure)**: Mean consecutive steps an LLM agent stays at the same firm, compared to its twin. Measures status-quo bias.
- **Missed Opportunity Rate**: Fraction of steps where the LLM chose "Stay" while its mathematical twin moved to a higher-wage firm. Quantifies risk aversion.
- **Reasoning Keyword Analysis**: NLP analysis of LLM reasoning traces to identify systematic justification patterns (e.g., "stability", "risk", "loyalty") correlated with suboptimal outcomes.
- **Macro Indicators**: Firm size distribution (Zipf exponent), Gini coefficient of wages, and labour flow (job creation/destruction rates) as a function of LLM penetration rate.

---

### 5. Expected Contributions

1. **A reusable benchmark** for testing LLM economic rationality in persistent, multi-agent economies — going beyond one-shot experiments to measure compounding consequences.
2. **Quantitative alignment risk scores** linking persona design choices to measurable welfare losses, providing actionable guidance for LLM deployment in economic systems.
3. **Empirical evidence** on whether LLM biases are *persona-faithful* (they implement the heuristic they are given) or *prompt-fragile* (they exhibit unpredictable deviations regardless of instruction).
4. **Scalability analysis** demonstrating the macro-economic fragility threshold — the agent fraction at which LLM irrationality destabilises emergent market properties.

---

### 6. Implementation Timeline

| Phase | Duration | Deliverables |
|:------|:---------|:-------------|
| **Phase 1**: Baseline Validation | Weeks 1–2 | Verify pure-math model reproduces Axtell firm-size distribution; unit tests pass; calibration plots |
| **Phase 2**: LLM Integration & Small-Scale Experiments | Weeks 3–5 | 50-twin experiment at 100K agents; Regret Index, Stickiness, and Missed Opportunity metrics computed; reasoning corpus collected |
| **Phase 3**: Multi-Model Comparison | Weeks 6–8 | Repeat Phase 2 with Llama-3.1-70B, GPT-4o-mini, and Gemma-2-9B to test model-scale effects on rationality |
| **Phase 4**: Macro Fragility Stress Tests | Weeks 9–11 | HPC deployment at 1M–120M agents; vary LLM penetration from 0.01% to 5%; measure Zipf exponent stability |
| **Phase 5**: Analysis & Reporting | Weeks 12–14 | Comprehensive analysis; alignment risk scoring framework; final report and open-source release |

---

### 7. Resources and Feasibility

- **Compute**: Single-workstation experiments (Phases 1–3) require only a modern CPU with 32 GB RAM. The Numba-JIT research model processes 100K agents in seconds per step. HPC experiments (Phase 4) target an existing cluster allocation.
- **LLM API**: Groq API for low-latency inference on open-weight models (Llama-3.1). At 50 agents × 200 steps × 5 personas, total API calls per experiment are approximately 50,000 — well within free-tier or minimal-cost budgets.
- **Existing Codebase**: The prototype, research model, LLM integration layer, twin-study orchestrator, and visualisation pipeline are already implemented and tested. This project extends and refines existing infrastructure rather than building from scratch.

---

### 8. Conclusion

Deploying LLMs as economic agents is no longer hypothetical — it is happening. This project provides the simulation infrastructure, experimental protocol, and analytical framework to rigorously answer whether LLMs can be trusted with economic decisions, and to quantify the alignment risk when they cannot. By grounding the analysis in a well-established computational economics model and using a controlled twin-study design, we move beyond anecdotal "LLMs are biased" observations toward precise, actionable measurements of economic misalignment. The result is not only a contribution to the AI alignment literature, but a practical toolkit for any organisation deploying LLM agents in economically consequential settings.

---

### 9. References

1. Axtell, R. L. (2001). Zipf Distribution of U.S. Firm Sizes. *Science*, 293(5536), 1818–1820.
2. Epstein, J. M., & Axtell, R. (1996). *Growing Artificial Societies: Social Science from the Bottom Up*. MIT Press.
3. Axtell, R. L. (2018). Endogenous Firm Dynamics and Labor Flows via Heterogeneous Agents. In *Handbook of Computational Economics*, Vol. 4, 157–213. Elsevier.
4. Kahneman, D., & Tversky, A. (1979). Prospect Theory: An Analysis of Decision under Risk. *Econometrica*, 47(2), 263–291.
5. Horton, J. J. (2023). Large Language Models as Simulated Economic Agents: What Can We Learn from Homo Silicus? *NBER Working Paper* No. 31122.
6. Brand, J., Israeli, A., & Ngwe, D. (2023). Using GPT for Market Research. *Harvard Business School Working Paper* 23-062.
7. Chen, Y., Liu, T. X., Shan, Y., & Zhong, S. (2023). The Emergence of Economic Rationality of GPT. *Proceedings of the National Academy of Sciences*, 120(51), e2316205120.
8. Guo, F., et al. (2024). Large Language Model Based Agents for Software Engineering: A Survey. *arXiv preprint* arXiv:2409.02977.
9. Noy, S., & Zhang, W. (2023). Experimental Evidence on the Productivity Effects of Generative Artificial Intelligence. *Science*, 381(6654), 187–192.
10. Hubinger, E., et al. (2024). Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training. *arXiv preprint* arXiv:2401.05566.
11. Ngo, R., Chan, L., & Mindermann, S. (2024). The Alignment Problem from a Deep Learning Perspective. *ICLR 2024*.
12. Park, J. S., et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *Proceedings of the 36th ACM Symposium on User Interface Software and Technology (UIST)*.
13. Tesfatsion, L. (2006). Agent-Based Computational Economics: A Constructive Approach to Economic Theory. In *Handbook of Computational Economics*, Vol. 2, 831–880. Elsevier.
14. Binmore, K. (2007). *Playing for Real: A Text on Game Theory*. Oxford University Press.
15. Hendrycks, D., et al. (2023). An Overview of Catastrophic AI Risks. *arXiv preprint* arXiv:2306.12001.

---

*Word Count: ~1,500 (excluding references)*
