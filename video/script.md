# Video script

The course asks for a video of 5 minutes or less, in mp4, that summarizes the project and its main results. It goes on YouTube as **unlisted**, and the link goes at the top of the report.

- **Two parts of about 2:20 each,** 330 to 345 spoken words apiece. At 150 words a minute, with a second between slides, the whole video runs about 4:40. Five minutes is the limit, so stop and cut if your part passes 2:25.
- **Ahad reads Part 1:** the question, the problem, the simulator and the baselines.
- **Sean reads Part 2:** the two governors, how we tested them, the results and the takeaways.
- **We record separately.** Ahad records Part 1 and sends the file to Sean. Sean records Part 2, joins the two parts, exports an mp4, and uploads it.

Each block names the slide that's on screen while you speak. The slides are in `video/slides.pdf`, a copy of [the deck on claude.ai](https://claude.ai/artifact/R36QpbdEbat3D29huS5bp3), where Ahad can edit them, and where the spoken lines below are the speaker notes. The deck's charts are redrawn from our result files, because the report's figures are sized for a page.

## How to record your part

- **Screen-record over the slides.** On a Mac:
  1. Open QuickTime Player, then choose File → New Screen Recording.
  2. Under Options, pick your microphone.
  3. Open `video/slides.pdf` in Preview, choose View → Slideshow, and record the whole screen. The arrow keys change slides.
  4. To save, choose File → Export As → 1080p.

  On Windows, open the PDF full screen (in Edge, press F11). The Xbox Game Bar (Win + G) records the screen the same way.
- **Read the whole script out loud once before you record.** Each part should take 2:10–2:25.
  - If you run long, drop the sentences marked *(cut if long)*.
  - Don't speed up.
- **Keep the edit easy:**
  - Leave two seconds of silence at the start and end of your part, and between slides. When joining the parts, Sean trims each pause to about a second.
  - If you stumble, pause, then restart the sentence. The editor cuts the bad take.
- **Say the numbers as written.** For example, "6.8" is "six point eight". These are the report's numbers, rounded for speech. The exact ones are in `report/tables/results_main.tex` and `results_diffs.tex`.

---

## Part 1: Ahad (0:00–2:20)

### Slide 1: Title

On screen: the title, both names, CSCE 642, and one fish stock with a well-set charge and with no charge.

> Hi, I'm Ahad Hussain. With Sean Feeney, our project asks one question: can reinforcement learning teach a governor to manage a shared fishery, even when the fleet is far more aggressive than it usually saw in training?

### Slide 2: The problem

On screen:
- eight harvesters around a fishery, and a governor that sets one charge;
- what the governor sees: the stock, the recent catch and the recent charges;
- what's hidden: each harvester's demand and how much it responds to the charge.

> Picture a fishery shared by eight harvesters. Each one fishes for itself, and left alone, they empty it. Our governor has one tool: a charge on every unit of catch. A higher charge makes harvesters ask for less, but aggressive ones ask for more and respond less. And it can't see who's in the fleet, only the fish stock and the recent catch and charges. So it has to infer the fleet from how the catch responds.

### Slide 3: Why it's sequential

On screen: the stock and the charge over the first 20 steps of one episode, under no charge, the stock rule and the informed reference. It's the episode in `report/figures/episode.pdf`. The plotted stock is the one at the start of each step, after regrowth. That's why the informed reference's line is at 62.5% of capacity, although it leaves about 50% in the water after each catch once the stock has recovered.

> The problem is sequential: the fish left in the water regrow, so today's charge shapes tomorrow's stock. In this episode, with no charge, a single step takes the stock from 30 percent of capacity to about 2. Good controllers charge heavily while the stock is low, then leave about half of capacity in the water, where it regrows fastest.

### Slide 4: The simulator

On screen:
- a Gymnasium environment, with 200-step episodes;
- a new fleet each episode: each harvester is ordinary (75%) or aggressive (25%), with a chart of what each type asks for as the charge rises;
- the reward: welfare from the catch, minus a charging cost, minus a depletion penalty;
- the key parameters, set by logged pilot runs (for example, a maximum charge of 3).

> We built the fishery as a Gymnasium environment. Each 200-step episode draws a new fleet, on average three quarters ordinary harvesters and one quarter aggressive. The reward is the harvesters' average log benefit from their catch, minus a small cost for charging, and a penalty if the stock falls below 10 percent of capacity. *(cut if long)* Logged pilot runs set the key parameters, such as the maximum charge of 3.

### Slide 5: The baselines

On screen:
- a table of the four baselines (no charge, a constant charge, a stock rule and adaptive feedback) and the informed reference, which knows the fleet;
- each one's number of tuning trials and its return on the training mix: 8.70 for the stock rule, 8.82 for the informed reference.

> We compare against four baselines that see exactly what the governor sees: no charge, a constant charge, a stock rule that charges more as the stock falls, and adaptive feedback. We tuned the last three on validation episodes. An informed reference also knows every harvester. The surprise: on the training mix, the stock rule comes within about a tenth of a point of it, because the stock alone carries most of the information. Knowing the fleet pays off mainly when the fleet is unusual, so that's where we tested. Over to Sean.

---

## Part 2: Sean (2:20–4:40)

### Slide 6: Two governors

On screen:
- PPO with a feedforward network and a 5-step history, against RecurrentPPO with an LSTM and 1 step;
- 5 seeds each, at 1M steps;
- training time per seed: 0.4 h for PPO, 5.7 h for RecurrentPPO;
- the learning curves, one line per seed, with a dot at the checkpoint we kept.

> Thanks, Ahad. We trained two governors with PPO, using the Stable-Baselines3 libraries. The feedforward one sees the last five steps of catch and charges. The recurrent one sees only the latest, and learns its own memory with an LSTM. After tuning each, we trained five seeds of each for a million steps: about 23 minutes a seed for PPO, and almost six hours for the recurrent one. Recurrent training became unstable late on. So for every seed, we kept the checkpoint that scored best on validation episodes, a rule we chose after seeing this.

### Slide 7: How we tested

On screen:
- the nine scenarios: the training mix; 50%, 75% and 100% aggressive; healthy start; depleted start; noisy demand; recruitment shocks; aggressive entry;
- 500 held-out episodes;
- error bars that count both seed-to-seed and episode-to-episode variation.

> Then we froze every policy and ran the same 500 held-out episodes in nine scenarios: the training mix, fleets that are 50 to 100 percent aggressive, healthy and depleted starts, noisy demand, recruitment shocks, and aggressive newcomers mid-episode. Our error bars count variation between seeds and between episodes.

### Slide 8: The main result

On screen: the return as the share of aggressive harvesters grows, a table of returns and depletion at 100% aggressive, and RecurrentPPO's lead over PPO and over the stock rule there.

> Here's the main result. On the training mix, both governors and the stock rule are within a tenth of a point of each other. But as the fleet gets more aggressive, PPO falls apart on some seeds. With a fully aggressive fleet, it averages about 1 and depletes the stock in 17 percent of episodes. The recurrent governor holds 6.8, and depletes it in under 1 percent. That's a lead of almost 6 points, with a 95 percent interval above zero. But its lead of 0.4 over the tuned stock rule isn't significant with five seeds.

### Slide 9: The other scenarios

On screen: RecurrentPPO's lead over the stock rule and over PPO in the five other scenarios, with 95% intervals.

> Elsewhere, the recurrent governor beats the stock rule by a little over a tenth of a point under recruitment shocks and aggressive entry: small, but clear. *(cut if long)* Under noisy demand, it didn't clearly beat PPO.

### Slide 10: Takeaways

On screen: three takeaways, and where the full results and the code are.

> So, with no model of the fishery and no knowledge of the fleet, both governors matched a tuned rule, and the recurrent one also held up on far more aggressive fleets. But it didn't clearly beat the tuned rule there, and its training was slow and unstable. With the final policies instead of the best checkpoints, it depletes the stock in more than half of the fully aggressive episodes. Thanks for watching!

---

## Where each claim comes from

Every number above comes from our own runs (200-step evaluation, 500 held-out episodes).

| Claim in the script | Source |
|---|---|
| With no charge, one step takes the stock from 30% of capacity to about 2% (and a second to under 1%, on the slide) | 0.30K, then 0.0224K and 0.0017K, the episode in `report/figures/episode.pdf` |
| Good controllers leave about half of capacity in the water | After step 50 of that episode, the median after each catch is 0.50K for the informed reference and 0.45K for the stock rule |
| The stock rule comes within about 0.1 of the informed reference on the training mix | 8.70 vs 8.82, `report/tables/results_main.tex` |
| About 23 min per PPO seed and almost 6 h per RecurrentPPO seed | 22.7 min and 5.7 h on average, `experiments/results/main_runs_*.json` |
| Both governors and the stock rule are within 0.1 on the training mix | 8.76, 8.74 and 8.70, `results_main.tex` |
| PPO averages about 1 and depletes 17% at 100% aggressive | 1.06 and 17.4%, `results_main.tex`, `results_depletion.tex` |
| RecurrentPPO holds 6.8 and depletes under 1% | 6.81 and 0.6% |
| RecurrentPPO leads PPO by almost 6, with a CI above zero | +5.75 [+0.97, +12.82], `results_diffs.tex` |
| Lead over the stock rule of 0.4, not significant (and so no clear win "there", on slide 10) | +0.41 [−0.10, +0.77]. With 50% and 75% aggressive fleets, the interval also includes 0 |
| A little over 0.1 ahead with recruitment shocks and aggressive entry | +0.15 [+0.13, +0.18] and +0.11 [+0.05, +0.15] |
| Under noisy demand, it didn't clearly beat PPO | RecurrentPPO − PPO +0.03 [−0.02, +0.07] |
| The final recurrent policies deplete more than half of the fully aggressive episodes | 54.2%, against 0.6% for the best checkpoints, `results_depletion.tex` |

*AI use: at Ahad's request, Claude Code (Opus 5.5) drafted this script on 2026-12-01 from the report's results, and built the slides on 2026-12-02. OpenAI Codex reviewed both that evening, and Claude Code corrected them where its review was right. We edit them and speak the script ourselves.*
