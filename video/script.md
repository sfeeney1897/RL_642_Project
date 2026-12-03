# Recording script

The ten slides in `video/slides.pdf` are the recording deck. Ahad presents slides 1–5 and Sean presents slides 6–10. Aim for about 4 minutes 40 seconds total, including the handoff. The course limit is five minutes. The video has not been recorded.

Open the PDF full screen, select your microphone and screen-record your part. Advance one slide at each heading. Leave a brief pause at either end for editing. Combine the two recordings into one MP4. Once the team uploads the unlisted video, replace “Recording pending” at the start of the report with the link.

## Part 1 · Ahad

### 1 · The question

> Hi, I’m Ahad Hussain. Sean Feeney and I asked whether a governor trained on mostly ordinary harvesters can keep a fishery productive when every harvester is aggressive. The two curves show why its decisions matter. The same starting stock can recover or collapse depending on what the governor charges.

### 2 · Who learns

> Eight harvesters share the stock. Only the governor learns. Each harvester follows a fixed rule for how much fish to request at a given price. Aggressive harvesters ask for more and respond less when the price rises. The governor can see the stock, the total catch and its past charges. It never sees individual demand. To learn how this fleet responds, it has to use what happened after its previous decisions.

### 3 · One season changes the next

> Follow the stock plot on the left. This episode starts at 30 percent of capacity. With no charge it drops to just over 2 percent after one step, already below the 10 percent depletion threshold. The informed rule aims to leave half of capacity immediately after fishing. That’s where growth is fastest. After regrowth, the next season starts at about 62 and a half percent, which is the dashed line you see.

### 4 · The simulator

> In training, each of the eight slots independently draws an aggressive harvester with a 25 percent chance. Some fleets therefore have more than two. The fleet stays fixed for the 200-step episode. The governor earns the harvesters’ average log benefit from the catch, pays a small cost for charging, and takes a penalty whenever the stock ends a step below the threshold.

### 5 · What a simple rule can do

> We compared no charge with three tuned rules. The strongest sets a higher charge when stock is low. On the training mix it scored 8.70, close to the 8.82 earned by a reference that knows the fleet. That reference targets a particular stock level, so another policy can still score higher on welfare. Sean will show what happened when we changed the fleet.

## Part 2 · Sean

### 6 · Fixed history and learned memory

> Thanks, Ahad. Feedforward PPO sees the last five catches and charges. RecurrentPPO sees only the latest pair, plus the stock, and carries an LSTM state. We trained five seeds per method for a million steps each. When recurrent training became unstable, we chose each run’s highest-scoring checkpoint on separate validation episodes. The dots show those choices. We also evaluated the final policies.

### 7 · How we tested

> We froze the policies and ran the same 500 held-out episodes per scenario for every controller. Four scenarios varied the chance of drawing aggressive harvesters. The other five changed starting stock, demand noise, regrowth or mid-episode entry. The error bars account for variation across both the training runs and the held-out episodes.

### 8 · Entirely aggressive fleets

> On entirely aggressive fleets, the selected recurrent policies scored 6.81, compared with 1.06 for feedforward PPO. The interval for that 5.75-point difference stayed above zero. The stock rule scored 6.41 and never depleted the stock on these episodes. The recurrent lead over that rule was only 0.41, and its interval included zero.

### 9 · Other disturbances

> From depleted starts, the recurrent policies gained 0.60 points over feedforward PPO. Under noisy demand their gap was only 0.03 and its interval crossed zero. The advantage depended on which part of the fishery changed.

### 10 · Why checkpoint choice matters

> On those same entirely aggressive fleets, recurrent depletion rose from 0.6 percent at the selected checkpoints to 54.2 percent at the end of training. Recurrent training also took about fifteen times as long per seed. The selected recurrent policies handled aggressive fleets better than feedforward PPO, but the simple stock rule remained a strong benchmark. Thanks for watching.

## Sources for recording

| Slides | Evidence |
|---|---|
| 1–4 | `fishery/config.py`, `fishery/dynamics.py`, `fishery/scenarios.py`, and the example in `report/figures/episode.pdf` |
| 5 | `report/tables/baselines.tex` and `report/tables/results_main.tex` |
| 6–7 | `experiments/results/main_runs_*.json`, `checkpoints_*.json` and `eval_h200.json` |
| 8–9 | `report/tables/results_main.tex`, `results_diffs.tex` and `results_depletion.tex` |
| 10 | `report/tables/best_vs_final.tex`, `results_depletion.tex` and the main-run timing manifests |

Claude Code drafted the original slides and script. OpenAI Codex revised both using the project’s implementation and recorded results.
