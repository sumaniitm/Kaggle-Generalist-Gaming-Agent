# Learning to Build Agents via the Kaggle Generalist Gaming Agent Competition

Dec 2, 2026 · @Suman Kumar Gangopadhyay

## The competition, in agent terms

You build one agent that plays 32 real-time browser games it has never seen, using only the screen and a short text description. That makes it a strong first agent project: it covers the full perceive, decide, act loop, and the game keeps moving while your agent thinks ([Kaggle overview](https://www.kaggle.com/competitions/generalist-gaming-agent), [GG Agents site](https://generalistgaming.org/)).

| Aspect | What is known |
| --- | --- |
| Games | 32 games across 10 genres, each played for 10 minutes of game time. The 4 sample games ship with the data and are the only ones whose `game_id`, `title` and `genre` reach the agent; the other 28 are never distributed |
| Observation (what it sees) | `obs.image`: JPEG of the current frame; its pixels are the action coordinates. `obs.frames`: frames since the last decision. `obs.history`: up to 8 earlier frames. `obs.info`: description, controls, `remaining_s`, width, height. `obs.last_action`: how the last reply went, including why it was refused. Every field is in `gga/protocol.py` |
| Action (what it does) | One of 11 tools per reply: `click`, `move`, `drag`, `scroll` (mouse at x, y); `press_key`, `hold_keys`, `key_down`, `key_up` (keyboard); `wait`; `sequence` (a timed program of up to 200 steps that runs while you think); `skip` (change nothing) |
| Real time | 20 frames per second, with a decision point every 4 frames (200 ms). A slow reply lands late but is never dropped. Every reply except `skip` replaces the inputs still running |
| Reward signal | None. The agent sees pixels and the brief, never the score |
| Memory | One `Agent` instance plays all 32 games back to back. When `obs.elapsed_s` drops near 0, a new game has started |
| Score | Per game: (value − floor) / (human − floor), clipped to 0–1. Doing nothing scores 0 and the human baseline scores 1. Each game measures progress its own way (points, money, levels) |
| Leaderboard | Public score = mean over 16 games, including the 4 samples. Private score = mean over the other 16, and it decides the ranking. The better private score of up to 2 selected submissions counts |
| Determinism | Games are repeatable; noise comes only from the agent. Sampling or uneven reply timing moves a score by about 0.001 to 0.01 |
| Starters | Two starter notebooks in the Code tab: an LLM-based agent and a decision-model agent |
| Submission | One notebook, internet off, at most 9 hours (CPU or GPU). GPU: one NVIDIA RTX Pro 6000 with 96 GB. Public data and pre-trained models allowed. The notebook writes `/kaggle/working/agent.py` and starts `GGAInferenceServer` in its last cell |
| Time limits | Startup (installs, model server, `Agent.__init__`) within 15 minutes. Each decision within 90 seconds, or that game ends at its best score so far. An exception or unusable reply plays `skip` |
| Feedback loop | About 6 hours per scored submission. Local runs report no score |
| Dates | Started 23 Nov 2026 · entry and team-merge deadline 22 Feb 2027 · final submission 1 Mar 2027 |
| Prize pool | $50,000 |

Two constraints shape this plan. First, scored feedback takes about 6 hours and local runs report no score, so you build your own score reader for the sample games in Phase 1 and learn mostly from local runs. Second, the game never waits, so a slow model only helps if inputs keep playing while it thinks; the `sequence` and `skip` tools make that possible (Phase 4). Play alone takes 32 × 10 min = 5 h 20 min of the 9-hour limit.

## Agent concepts you will learn, and where each one shows up

These twelve ideas cover most of agent design. The plan below teaches them in roughly this order, each one when the competition first needs it.

| Concept | Plain meaning | Where it shows up here |
| --- | --- | --- |
| Agent loop | Observe, decide, act, repeat | Every step: read frames, pick an action, send a key or click |
| Environment | The world the agent acts in; it takes actions and returns observations | A browser game run by the official harness |
| Observation space | What the agent receives each step | The current frame, frames since the last decision, up to 8 earlier frames, and the brief (description, controls, time left) |
| Action space | The fixed set of things the agent can do | 11 tools with parameters: mouse (click, move, drag, scroll), keyboard (press, hold, down, up), wait, sequence, skip |
| Policy | A function from observation to action, or to a probability per action | Your Agent.step(obs, tools), which returns one Action |
| Reward and score | A signal of how well the agent is doing | The 0 to 1 game score; the agent never sees it, so it must judge progress from pixels |
| Exploration vs exploitation | Trying new actions to learn vs repeating what works | On an unseen game, the first seconds go to finding which keys do anything |
| Latency budget | How long a decision may take before the world moves on | A decision point every 200 ms; a slow reply lands late while the game plays on |
| Fast/slow architecture | A cheap reactive policy every step, plus an expensive planner now and then | Queue a timed sequence of inputs, then reply skip while a larger model thinks |
| Memory | State kept across steps, games and sessions | What each key does in this game, and lessons carried to the next game |
| Generalization | Doing well on tasks you never trained on | 28 of 32 games are hidden, so tuning to the 4 practice games is the main trap |
| Evaluation harness | A repeatable way to measure the agent | Local runs report no score, so you build a score reader for the 4 sample games |

## The 13-week plan

There are seven phases from now to the 1 Mar 2027 deadline. Each phase teaches a few concepts, ends with a working agent that is better than the last one, and has a check that tells you when you are done. If you fall behind, shorten Phase 3 or 4. Never skip Phase 0, 1 or 6.

*Chart: Seven phases lead to the 1 Mar 2027 final submission (learning roadmap · 7 phases, 2 deadlines)*

Phases 1 to 5 take two weeks each. The 22 Feb entry deadline falls inside Phase 6, so finish rules and team admin during Phase 5.

### Phase 0 · Get oriented and onto the leaderboard (week 1, 2–8 Dec) · done 3 Dec

- **Learn:** read the Rules and Data tabs, then gga/protocol.py, which documents every observation and action field. Read Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) to pick up the vocabulary.
- **Build:** fork one of the two starter notebooks (LLM-based or decision-model), run it unchanged and submit it. Set up a local repo and the Kaggle CLI, download the dataset, and run one sample game locally with GGA\_HEADLESS=1 python -m gga.game --game off\_line --agent path/to/agent.py --minutes 1.
- **Done when:** you have any leaderboard score, and you can play one practice game locally and watch a recording or trace of it.

**Notebook walkthrough:** [Drex Max starter notebook, cell by cell](https://claude.ai/artifact/DEa6zasGuzDCTApVRJUE5b) explains every cell of the notebook behind the 0.056 baseline, and where to change it.

**Harness walkthroughs** (one doc per file in `gga/`):

- [gga/protocol.py explained](https://claude.ai/artifact/YNAWwiywnyvAL9MDJKsQtR): the contract between harness and agent: `Observation`, `Action`, the 11 tools and the timing rules
- [gga/game.py explained](https://claude.ai/artifact/QC2YSXyMeShTSLxsom9U6m): the `Game` class that runs one game: the driver, when replies take effect, scoring, and the `python -m gga.game` command
- [gga/runner.py explained](https://claude.ai/artifact/JwTJoBh3D8tXxFm5SZ2ddD): the local evaluation runner: its three processes, timeouts, crash replays, and the run folder it writes
- [gga/agent\_worker.py explained](https://claude.ai/artifact/9Dj39Trq97TmetSKU1gj1c): how your agent is loaded and run in its own process, the 90 s and 15-minute limits, and what makes a reply unusable

#### Reading your first local run

A 1-minute local run of `off_line` returns about 300 steps, about 1,200 frames and `score: null`. That is a healthy run. The numbers come from two clocks.

- **Frames:** the game draws 20 frames a second, so each frame lasts 1000 ms ÷ 20 = 50 ms.
- **Decision points:** the harness accepts a new instruction only on every 4th frame, so 4 × 50 ms = 200 ms apart, or 5 a second. Between them the last instruction keeps running. A late reply takes effect at the next decision point after it arrives.

| Time | Frame | What happens |
| --- | --- | --- |
| 0 ms | 1 | Decision point: the agent can act |
| 50 ms | 2 | The last instruction keeps running |
| 100 ms | 3 | The last instruction keeps running |
| 150 ms | 4 | The last instruction keeps running |
| 200 ms | 5 | Next decision point |

| Output field | Example run | Expected for 1 minute | Meaning |
| --- | --- | --- | --- |
| `steps` | 299 | Up to 300 (60 s × 5) | Replies the agent made; near 300 means it acted at almost every decision point |
| `frames_seen` | 1,196 | About 1,200 (60 s × 20) | Frames the agent received |
| `action_error_count` | 0 | 0 | Replies the harness refused |
| `score` | null | null | Local runs report no score; the Phase 1 score reader fills this gap |

Watch `steps` as the agent gets heavier. A model that takes 1 s per reply manages about 60 steps a minute, and the game moves on between replies.

### Phase 1 · The agent loop (weeks 2–3, 9–22 Dec) · done 17 Dec

- **Learn:** environments, observations, actions and episodes. Do the [Gymnasium](https://gymnasium.farama.org/) basic tutorial (CartPole) to see the reset/step loop in a tiny world first.
- **Build:** three agents and a score reader. (1) Random over the full action space. (2) Random over only the keys the game description mentions. (3) A hand-scripted agent for one practice game. (4) A score reader: local runs report no score, so for each sample game write a function that reads progress off the screen (crop the score area, then template matching or OCR). Log every step: time, action, decision latency and the reader's score.
- **Done when:** a local table shows each agent's score on each practice game, and you can explain why agent 2 beats agent 1 (or why it does not).

### Phase 2 · Perception: reading the screen and the description (weeks 4–5, 23 Dec–5 Jan) · started 17 Dec

- **Learn:** frames as NumPy arrays, frame differencing, and simple features with OpenCV (motion, colour blobs, the player's position). Parsing short text instructions into structure. How replies interact with time: every reply except skip replaces the inputs still running, and obs.last\_action tells you when a reply was refused.
- **Build:** a description parser that maps the text to a candidate action set. An action probe that tries each candidate key in the first few seconds and measures how much the screen changes, so the agent learns which keys matter. Feed both into a rule-based (heuristic) policy.
- **Done when:** the heuristic agent beats both random agents on at least 3 of the 4 practice games, and every decision stays inside your latency budget.

#### The four sample games, as seen in 2-minute random-agent recordings (17 Dec)

| Game | How it plays | To start | To play again after the end | Score on screen | Random agent in 2 minutes |
| --- | --- | --- | --- | --- | --- |
| `off_line` | Real-time: keep a square on a vertical line, dodge orange squares, catch blue ones | Space | Space on the title screen | “Score” top left; 1 point per 1/6 s on the line | Best life 45; only restarted by chance |
| `asteroid_capitalist` | Real-time shooter: WASD or arrows to fly, mouse to aim, hold left button to fire | Click the PLAY button | Click PLAY on the “you earned $N” screen | “$ N” top centre; lives as ship icons top left | About 30 s on the menu, about 60 s playing, earned $170, then stuck about 30 s on the end screen |
| `blarglike` | Turn-based grid game: one step per arrow press; every move costs battery (50) | Any key | Press R once the battery reaches 0 | “Score: N” in the top status bar, with battery and floor | Score 1; battery gone within a minute, then stuck for the rest: R is not in its key list |
| `cavebots` | Real-time strategy: left-click to dig, right-click to move, Q W E R to build, arrows scroll | Click PLAY (it wandered into Settings first) | Click OK after a battle, then PLAY | Energy, Iron and Stone in the bottom bar; which counts as the score is not yet clear | About 30 s in menus, then mostly “can’t dig here” clicks |

What they share, and what Phase 2 builds on:

- **Every game starts and ends on a screen that needs one specific action**, and the controls text names it every time. The random agent lost a quarter to half of its time on these screens. The cheapest general gain is a stuck detector: if the screen barely changes for a few turns, try the start and restart actions the text names, then Space, Enter and R, then clicks on button-like boxes.
- **The controls text is detailed and accurate.** It names keys, mouse use and even the end-screen message, so reading it well pays off, and later a language model can read it better than rules.
- **An action probe must allow for motion the agent did not cause.** Blarglike only changes when you act, so screen change after a key is a clean signal. In Asteroid Capitalist things move anyway, so compare against a turn where the agent did nothing.
- **The score is always on screen as text**, in a different place per game. A general score reader needs text reading (OCR); until then, time spent playing (not on menus) is a fair general proxy.

### Phase 3 · Learned policies (weeks 6–7, 6–19 Jan)

- **Learn:** how policies are learned from reward (policy gradients, PPO) and from examples (behavioural cloning). Work through the first units and the PPO unit of the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course), and run [CleanRL](https://github.com/vwxyzjn/cleanrl)'s PPO on one Atari game to watch a training curve.
- **Build:** pick one route. (a) Start from the decision-model starter notebook and wrap its model with your Phase 2 action filter and probe. (b) Otherwise, train a small CNN by behavioural cloning on traces from your best heuristic agent.
- **Done when:** you can say, with numbers, whether the learned policy beats your heuristic on the practice games, and what it costs in inference time.

### Phase 4 · Foundation models and the fast/slow split (weeks 8–9, 20 Jan–2 Feb)

- **Learn:** vision-language models (VLMs), quantisation, and running a model offline on one GPU. Gemma 4 is linked to this competition on [Kaggle Models](https://www.kaggle.com/models/google/gemma-4/competitions). With 96 GB of VRAM and public pre-trained models allowed, memory will not limit you; latency and the 15-minute startup will. The dataset's kit/ folder includes compressed-tensors for loading 4-bit weights. Internet is off during the run, so attach the weights to the notebook as a Kaggle Model or Dataset. Prompt for structured output (JSON), not free text.
- **Build:** a slow planner that runs every few seconds on the current frame and the description, and returns a short strategy as weights over actions (for example "move right, jump at gaps, avoid red"). The fast policy runs every frame using those weights. The harness gives you the mechanism: reply with a timed sequence (up to 200 steps), then reply skip while the planner thinks, so inputs keep playing. Start from the LLM-based starter notebook, and keep every decision far below the 90-second limit.
- **Done when:** fast plus slow beats fast alone on the practice games without breaking the time budget, or you have numbers that show why it does not.

### Phase 5 · Memory and continual learning (weeks 10–11, 3–16 Feb)

- **Learn:** episodic and semantic memory, reflection (writing short lessons after each game), and multi-armed bandits (UCB, Thompson sampling) for choosing among strategies.
- **Build:** per-game memory (which keys mattered, what raised the score) and cross-game memory (strategies that worked for each kind of game). Detect a new game when obs.elapsed\_s drops near 0: reset per-game memory, keep cross-game memory. In the first minutes of a new game, use a bandit to choose among the stored strategies.
- **Done when:** with the practice games played in sequence, memory on beats memory off by a measurable margin.
- **Deadline:** accept the rules and form any team before 22 Feb.

### Phase 6 · Harden and ship (weeks 12–13, 17 Feb–1 Mar)

- **Learn:** ablation studies (turn one component off at a time), run-to-run variance, failure handling.
- **Build:** fallbacks (if the model crashes or runs slow, drop to the heuristic), timeouts and GPU-memory checks. Make the agent deterministic where you can (no sampling, steady reply timing), so a rerun scores the same and a difference between versions is real, not 0.001 to 0.01 of noise. Pick your two final submissions knowing that the public score includes the 4 sample games you tuned on; only the other 16 hidden games decide the ranking.
- **Done when:** final submissions are selected before 1 Mar. Optionally, post a short write-up in the competition's Discussion tab; explaining what worked is the best test of what you learned.

## Weekly rhythm

Run one experiment a week: one hypothesis, one change, one measurement, one note. The slow leaderboard makes this loop the main way you learn.

1. **Start of week:** write the hypothesis in the log below (for example, "limiting actions to the described keys raises mean score").
2. **Mid-week:** build the smallest change that tests it.
3. **Measure locally:** run every sample game with your score reader; record the score and decision latency per game. Repeat runs only if the agent samples or its timing varies, since the games themselves are repeatable.
4. **Submit sparingly:** once or twice a week. Treat the leaderboard as a check, not a tuning signal: its public score includes the 4 sample games, so it flatters an agent tuned to them.
5. **End of week:** write what changed, the numbers, what surprised you and the next hypothesis.

Habits that pay off:

- **Hold out one practice game.** Develop on three and check on the fourth, to mimic the 28 hidden games.
- **Version everything.** One git tag = one notebook version = one log row.
- **Watch replays, not only scores.** Most agent bugs are obvious in a trace.
- **Track the latency tail.** Real-time failures hide in the slowest 1% of steps, not the average.

| Week | Hypothesis | Change | Local mean score | Leaderboard score | Lesson |
| --- | --- | --- | --- | --- | --- |
| 1 | Starter notebook runs end to end | Forked the Drex Max public notebook, unchanged |  | 0.056 |  |
| 2 | Knowing the game beats random: scripted > keys > random | random\_agent, keys\_agent, off\_line\_agent on off\_line | Best-life score: random 45, keys 15, scripted 30 |  | Ranking came out the opposite of the hypothesis; cause still to find |
| 3 | Fixing each death in turn lets the scripted agent beat random | off\_line\_agent v2–v4: latency compensation, blue squares, wait for a clear line, then a planner over all falling squares | Best life v2 38, v3 37, v4 63 (random 45); on the line 65% → 73% of the run; 10 s on the line per life (v1: 2.9 s) |  | Diagnose each death from the video; act on where things will be; plan over every threat, in the 12 px steps the player can actually take |

## Learning resources

Start each phase with its resource here, and stop reading once you can build that phase's agent. Building teaches more than reading.

| Resource | Phase | Why it is here |
| --- | --- | --- |
| [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (Anthropic) | 0 | Vocabulary and patterns: loops, routing, planners, when to keep it simple |
| [GG Agents benchmark site](https://generalistgaming.org/) and its [FAQ](https://generalistgaming.org/faq/) | 0 | The organisers' own description of scoring, observations and actions |
| [Kaggle Learn: Intro to Game AI and Reinforcement Learning](https://www.kaggle.com/learn/intro-to-game-ai-and-reinforcement-learning) | 1 | A short, hands-on introduction to game agents inside Kaggle notebooks |
| [Gymnasium docs](https://gymnasium.farama.org/) | 1 | The standard reset/step environment interface, with small worlds to practise on |
| OpenCV and NumPy tutorials | 2 | Frame differencing, colour masks and blob detection for reading the screen |
| [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course) | 3 | Free and practical: Q-learning, policy gradients, PPO |
| [CleanRL](https://github.com/vwxyzjn/cleanrl) | 3 | Single-file RL implementations you can read top to bottom |
| [Sutton and Barto, Reinforcement Learning (2nd ed.)](http://incompleteideas.net/book/the-book-2nd.html) | 3 (reference) | The textbook; dip into chapters 2 (bandits) and 13 (policy gradients) |
| [Gemma 4 on Kaggle Models](https://www.kaggle.com/models/google/gemma-4/competitions) | 4 | An open model family linked to this competition, usable offline |
| [Towards Generalist Game Players](https://huggingface.co/papers/2605.09965) (survey) | 4–5 | Map of the field: datasets, models, harnesses and benchmarks for game agents |
| [Game-TARS](https://arxiv.org/abs/2510.23691) (ByteDance) | 4–5 | How a large generalist game agent handles keyboard and mouse actions and reasoning |
| [A public competitor repo](https://github.com/Integ/Generalist-Gaming-Agent) | 0–6 | One layout for agent code, local evaluation, trace viewing and notebook packaging |

## Open questions to settle in week 1

The Kaggle Rules and Data tabs (2 Dec) answer most questions; the facts are in the overview table. Three remain, and you can settle all of them in week 1.

- [ ] Do the Leaderboard or Submissions pages show per-game scores, or only the mean? Per-game scores would be your only view of the hidden games.
- [ ] How many submissions a day are allowed (a public repo says 5)?
- [ ] What does each starter notebook score, and how long does each of its decisions take? Submit both once to get a baseline.

Sources used for this plan: the Kaggle Rules and Data tabs (shared as text and screenshots, 2 Dec), the [Kaggle overview](https://www.kaggle.com/competitions/generalist-gaming-agent), the GG Agents [home](https://generalistgaming.org/), [benchmark](https://generalistgaming.org/benchmark/), [competition](https://generalistgaming.org/competition/) and [FAQ](https://generalistgaming.org/faq/) pages, [Kaggle's launch post](https://x.com/kaggle/status/2124936653387301351) (entry deadline), and [a public competitor repo](https://github.com/Integ/Generalist-Gaming-Agent) (submission limits).
