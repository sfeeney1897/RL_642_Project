# Video script

The course asks for a video of 5 minutes or less, in mp4, that summarizes the project and its main results. It goes on YouTube as **unlisted**, and the link goes at the top of the report.

The video is for someone who has never seen the project. The slides use the report's names. Ahad explains the problem in everyday words: the lake is the fishery, the fee is the charge, a greedy person is an aggressive harvester, a game is an episode, and points are the reward. From slide 6 on, we use the report's names out loud too. The small print at the bottom of the slides has the statistics.

- **Part 1 is recorded.** Ahad reads slides 1 to 6: the fishery, the charge, how a governor learns, and our two benchmarks. It was `video/part1.mp4`, and took 3:34.
- **The finished video is `video/final.mp4`** (4:47, https://youtu.be/UGIPJYOC1Xg). It joins both parts as "How to finish the video" says. `video/part1.mp4` was removed from the repository after that, and git history still has it.
- **Sean reads Part 2,** slides 7 to 11: the two governors, their training, the results, and what we learned. Sean is also responsible for the finished video.
- **Five minutes is the limit, so aim for about 1:50 in Part 2.** If you run long, leave out the sentence marked *(cut if long)*. Part 1 has to get about 25 seconds shorter too (see "How to finish the video").

Each block names the slide that's on screen while you speak. The slides are in `video/slides.pdf`, and in `video/slides.key` for Keynote. Both are copies of [the deck on claude.ai](https://claude.ai/artifact/R36QpbdEbat3D29huS5bp3), where Ahad can edit them. The deck and the Keynote file have the spoken lines below as speaker notes. The charts are drawn from our result files.

## How to record Part 2

- **Record only your voice, one clip per slide.** You don't need to show the slides. Any recorder works, such as Sound Recorder on Windows.
- **Mistakes are fine.** If you stumble, pause for a second and say the whole sentence again.
- **Use your own words.** Change any line that you wouldn't say like that. Keep the names and the numbers, and these words, because the sentences are wrong without them:
  - "**about** as good as our two benchmarks" and "we only decided that after we saw this" (slide 8);
  - "a 25 percent **chance**" and "in **less than** 1 percent" (slide 9);
  - "we can't say for sure" (slide 10);
  - "**only** if we pick its best checkpoints" (slide 11).
- **Keep the sound even.** Use the same room, the same microphone and the same distance for every clip.

## How to finish the video

1. **Put Part 2 after `video/part1.mp4`,** with each clip over its slide (pages 7 to 11 of `video/slides.pdf`). Part 1 is 1920 × 1080 with 30 frames a second. Make your voice about as loud as Ahad's.
2. **Keep it under 5 minutes.** These sentences can go from Part 1 without losing the thread. The times are those of `video/part1.mp4` as it is now, so cut in this order, from the end to the start. All four together save 25 seconds, and leave 1:51 for Part 2.

| Slide | Sentence | Cut from | to | Saves |
|---|---|---|---|---|
| 6 | "And now, I'm going to pass it along to Sean …" | 3:26.4 | the end | 7 s |
| 6 | "In this example that we have, they both do the same thing with the typical group." | 3:07.0 | 3:11.7 | 5 s |
| 4 | "So in this toy example, we set the initial population … of the lake." | 1:31.2 | 1:39.4 | 8 s |
| 3 | "However, it will be fewer fish than if the fee were lower. And here is the most difficult part." | 0:57.3 | 1:02.6 | 5 s |

3. **Upload it to YouTube as unlisted,** and send Ahad the link for the top of the report.
4. **If you use an AI tool to edit,** add it to the AI-use section (`report/sections/ai_use.tex`) and to the README.

---

## Part 1: Ahad (3:34)

These lines are what Ahad says in the recording.

### Slide 1: Learning to Govern Self-Interested Agents

On screen: the title, both names, CSCE 642, and the same fishery twice. With no charge, the stock collapses. With the right charge, it recovers.

> Hello, my name is Ahad Hussain. My partner is Sean Feeney. For our project, we wanted to see if we could train an AI regulator using reinforcement learning, in order to prevent self-interested agents from overfishing a body of water.

### Slide 2: With no charge, the stock collapses in five steps

On screen: eight harvesters, and six pictures of the stock, one step after another: 100%, 79%, 61%, 40%, 12%, and under 1%.

> So, imagine you have a lake full of fish, and you have eight fishermen who are harvesting fish as greedily as possible. With nobody in charge, eventually, that lake is going to become empty, because the fish stocks are going to become depleted faster than the fish population can regenerate itself.

### Slide 3: The governor's only tool is one charge for everyone

On screen:
- how many fish an ordinary and an aggressive harvester want with no charge, a medium charge (1) and a high charge (2);
- what the governor sees (the stock, the total catch, and its own past charges), and what it can't see (how aggressive each harvester is).

> In order to prevent a total collapse of the fish population within the lake, we want to put an AI regulator, that we are calling the governor, in charge of the lake itself. However, rather than directly intervening and preventing fishermen from catching fish, the AI instead will charge a fee for every fish caught. The higher the fee, the less fish people will catch. With a medium fee, a normal person will eventually just stop fishing. But a greedy person will still catch fish. However, it will be fewer fish than if the fee were lower. And here is the most difficult part. The AI regulator cannot see which fishermen are individually greedy. It can only see how much fish is left, how much fish got caught in aggregate, and what it actually charged as a toll fee.

### Slide 4: The right charge lets the stock recover

On screen:
- the stock over 20 steps, starting at 30% of the carrying capacity, with no charge and with the right one;
- the critical threshold at 10%, below which the stock is depleted;
- the total catch in 200 steps: 0.8 times the carrying capacity with no charge, and 24.8 times with the right one.

> The governor has a dual responsibility. It has to let fishermen catch a healthy harvest, but also, at the same time, it has to keep the fish population above a critical threshold. For our project, we chose 10 percent of the carrying capacity of the environment as our critical threshold. So in this toy example, we set the initial population of fish to be approximately 30 percent of the total carrying capacity of the lake. So what this means is, initially, the governor is going to charge a very high fee. And so people are barely going to fish, and this gives the fish population an opportunity to rebound. Then the governor is going to lower the fee, and this is going to allow people to fish again. And so in practice, this allows the fishermen to actually catch more fish on average over the long term, compared to if there were no fee at all.

### Slide 5: The governor learns by trial and error

On screen:
- the loop: the governor sets one charge for everybody, and gets the new stock, the total catch and a reward;
- the random draw: every episode has a new group, in which each harvester is aggressive with a 25% chance;
- what makes the reward go up and down;
- 5,000 training episodes of 200 steps each.

> So, how do we actually teach an AI to do this? By modeling it as a reinforcement learning problem. We built the lake as a game. Every round, the AI sets a fee, people will fish, and some of the fish will actually grow back. The AI gets points when people catch fish, it loses a few points if it institutes a very high fee, and it will lose a lot of points if the fish population drops below 10 percent. At first, the AI was clueless, but as it plays about 5,000 games, it figures out what policies work in order to maintain a healthy and sustainable fish population.

### Slide 6: Two benchmarks: one to beat, one to aim for

On screen: the stock rule (the one to beat) and the informed reference (the one to aim for). For each, an example with the stock at 60%: what it charges a typical group and an all-aggressive one, and how much stock is left after they fish.

> In order to know if our governor is any good, we compare it against two benchmarks. The first one is the stock rule, which follows a very simple pattern. The lower the stock or fish population, then the higher the charge. It sees only the stock and not who is fishing. That is the one that our governor has to beat. The second one is called the informed reference. It's basically psychic. It knows what every harvester wants, so it can pick the right charge for the entire group. It's the closest we have to an ideal, so that's the one our governor should aim for. In this example that we have, they both do the same thing with the typical group. However, if every harvester is aggressive, the stock rule isn't able to tell, and so the stock will drop to 26 percent. The informed reference will charge more, and so the stock only drops to 50 percent. A good governor should land between the two. And now, I'm going to pass it along to Sean so he can dive into more details with regards to the process of training our AI governor.

---

## Part 2: Sean (about 1:50)

### Slide 7: Our two governors remember in different ways

On screen: why the governor needs to remember (every episode has a new random group, and past catches show how aggressive it is), what each governor sees, and how long a seed takes to train.
- PPO: the stock, the last five catches and the last five charges; 23 minutes.
- RecurrentPPO: the stock, the latest catch and the latest charge, plus its own memory; 5.7 hours.

> Thanks, Ahad. Every episode has a new random group of harvesters, and the governor has to figure out from past catches how aggressive they are. We trained two governors. PPO sees the last five catches and charges. RecurrentPPO only sees the latest ones, but its LSTM learns what to remember.

### Slide 8: RecurrentPPO learns the task, then gets unstable

On screen: RecurrentPPO's return on validation episodes during training, one line for each seed, with both benchmarks at the top and a dot on each checkpoint that we kept.

> This is RecurrentPPO during training. Each blue line is one of five random seeds, and higher is better. Halfway through, all five are about as good as our two benchmarks. But then some drop again, so we kept each seed's best checkpoint. To be honest, we only decided that after we saw this.

### Slide 9: Aggressive groups break PPO, but not RecurrentPPO

On screen:
- the mean return when each harvester is aggressive with a chance of 25% (as in training), 50%, 75% and 100%, for both governors and both benchmarks;
- the share of episodes that deplete the stock when all 8 are aggressive.

> Now the main test. In training, each harvester had a 25 percent chance of being aggressive. So we tested 50, 75 and 100 percent, with no extra training. PPO, in orange, breaks down. When everybody's aggressive, it depletes the stock in 17 percent of episodes. RecurrentPPO, in blue, stays between the two benchmarks, and depletes it in less than 1 percent.

### Slide 10: But the stock rule does about as well

On screen:
- the return of each RecurrentPPO seed when all 8 are aggressive, with lines at the stock rule's 6.41 and the informed reference's 7.64;
- the mean return of all three in five other tests.

> So is it better than the stock rule? Maybe a little. On the left, everybody's aggressive, and each dot is one seed. Three beat the stock rule, the green line, but two came out just under it, so we can't say for sure. *(cut if long)* In the five other tests on the right, they're all about the same.

### Slide 11: What we learned

On screen: three takeaways, and where the full results and the code are.

> So what did we learn? A governor can learn to protect a fishery from rewards alone, and RecurrentPPO even holds up with much more aggressive groups. But only if we pick its best checkpoints, and a simple stock rule does about as well. So we wouldn't trust it with a real fishery yet. Thanks for watching!

---

## If somebody asks

| Name | What it means |
|---|---|
| carrying capacity | The most fish that the fishery can support (*K*). |
| stock | How many fish are left, as a share of the carrying capacity (*S/K*). |
| critical threshold | 10% of the carrying capacity. Below it, the stock is **depleted**, and the governor loses a lot of reward. |
| charge (the fee) | What harvesters pay on every fish they catch (τ). It goes from 0 to 3, and it's the same for everybody. |
| ordinary and aggressive harvesters (normal and greedy people) | Aggressive ones want more fish, and a charge puts them off less. |
| step, episode (a round, a game) | In a step, the governor sets a charge, the harvesters fish, and the stock grows back. An episode is 200 steps, and starts with a new random group. |
| typical group | The average group in training: 6 ordinary and 2 aggressive harvesters. Each one is aggressive with a chance of 25%. |
| reward, return (points, the score) | The reward is what the governor gets at each step. The return adds up an episode's rewards, with later ones counting a bit less (discount factor 0.99). |
| seed, checkpoint | A seed is one training run, with its own random start. A checkpoint is a copy of the governor, saved every 100,000 steps of training. |
| PPO, RecurrentPPO | The algorithms that train our two governors. RecurrentPPO is PPO with an LSTM, a network that carries a memory from step to step. |
| stock rule | Our strongest baseline. It sees only the stock, and charges 3 below 20%, 0 above 70%, and a straight line in between. |
| informed reference | The only controller that knows what every harvester wants. It tries 201 charges from 0 to 3, and takes the one that leaves the stock closest to half of capacity, where fish grow back fastest. |

- **How are the harvesters drawn?** At the start of every episode, each of the eight becomes ordinary or aggressive at random. Then it gets its own two numbers, drawn from its type's range: how many fish it wants, and how strongly it reacts to the charge. The governor never sees any of this. The group stays the same for the whole episode, except in the aggressive-entry test, where newcomers arrive at step 100. With a 25% chance, a group has 2 aggressive harvesters on average, but it can have any number from 0 to 8.
- **Is the critical threshold the same as half of the capacity?** No. 10% is the danger line, and a governor loses 1 point for every step below it. Half of the capacity is the healthy level, because fish grow back fastest there. The informed reference aims for it.
- **If everybody pays the same charge, how does knowing the harvesters help?** It can add up what the whole group will catch at any charge, so it can pick the right charge for that group. It can't charge one harvester more than another.
- **Does the informed reference help to train our governors?** No. It runs by itself in the same test episodes, and we compare the returns.
- **Is the informed reference the best possible?** We can't prove that. It has the highest mean return in eight of our nine scenarios. But it only plans one step ahead, and RecurrentPPO did a bit better with recruitment shocks (8.17 against 8.08). Finding the true best would take dynamic programming, which is future work.
- **Does RecurrentPPO hold up because of its memory?** We didn't test that. The two governors also differ in their networks, inputs and learning rates.

## Where each claim comes from

Every number above comes from our own runs. The returns and the depletion rates come from the 200-step evaluation, with 500 held-out episodes in each scenario.

| Slide | Claim | Source |
|---|---|---|
| 2 | With nobody in charge, the lake becomes empty | 100%, 79.4%, 60.5%, 39.5%, 11.9% and 0.9% of capacity, with the harvesters of the episode in `report/figures/episode.pdf` |
| 3 | With a medium fee, a normal person stops fishing, and a greedy person still catches fish, but fewer | If *K* is 100 fish, a mid-range ordinary harvester asks for 3 − 4.5τ and an aggressive one for 6 − 3τ (`fishery/populations.py`). Medium is τ = 1 and high is τ = 2 |
| 4 | A dual responsibility: a healthy harvest, and a stock above the critical threshold, which is 10 percent of the carrying capacity | The reward in `fishery/dynamics.py`: the catch adds to it, and a stock under `s_crit_frac` = 0.1 takes 1 a step away (`fishery/config.py`) |
| 4 | Starting at 30 percent, a very high fee first, so people barely fish and the fish rebound, and then a lower fee | The stock rule in the episode of `report/figures/episode.pdf`: a charge of 2.40 and a catch of 1.1% of capacity in the first step, then a charge of 0.74 and a stock of 57.6% at the start of each step. With no charge, 2.2% is left after one step and 0.2% after two |
| 4 | People catch more fish over the long term than with no fee | Mean total harvest on the training mix over 200 steps: 24.75*K* with the stock rule and 0.79*K* with no charge, `experiments/results/eval_h200_summary.csv` |
| 5 | It loses a few points for a very high fee, and a lot below 10 percent | At most 0.05 a step for the charge, and 1 a step for depletion. A good step earns about 0.1 |
| 5 | About 5,000 games | 1 million steps for each training seed, at 200 steps an episode |
| 6 | The stock rule is the one to beat, and the informed reference is the closest we have to an ideal | The stock rule beats our other baselines in all nine scenarios, and the informed reference has the highest mean return in eight, `experiments/results/eval_h200_summary.csv` |
| 6 | With a typical group, they both do the same. If everybody is aggressive, the stock drops to 26 percent with the stock rule, and only to 50 percent with the informed reference | Our own controllers with mid-range harvesters and a stock of 60%. Typical group: both charge 0.60 and leave 49.8%. All aggressive: the stock rule still charges 0.60 and leaves 26.4%, and the informed reference charges 1.59 and leaves 50.2% |
| 5, 7, 9 | Every episode has a new random group. Each harvester is aggressive with a chance of 25 percent in training, and 50, 75 and 100 percent in the main test | `sample_population` and the mixes `TRAINING`, `MIXED_50`, `AGGRESSIVE_HEAVY` and `AGGRESSIVE_ONLY` in `fishery/populations.py` |
| 7 | On screen: 23 minutes and 5.7 hours per seed | 22.7 min and 5.7 h on average, `experiments/results/main_runs_*.json` |
| 8 | All five are about as good as the two benchmarks halfway through, and then some drop again | Validation returns of 8.58 to 8.73 at 500,000 steps, and 2.1 to 8.6 at 1 million, `experiments/results/checkpoints_recurrent_ppo.csv`. The stock rule gets 8.65 and the informed reference 8.76, `pilots/results/baselines.json` |
| 9 | When everybody's aggressive, PPO breaks down, and RecurrentPPO stays between the two benchmarks | 1.06 for PPO, and 6.41 < 6.81 < 7.64 for the other three, `report/tables/results_main.tex`. RecurrentPPO's lead over PPO is +5.75, 95% interval [+0.97, +12.82], `results_diffs.tex` |
| 9 | PPO depletes the stock in 17 percent of those episodes, and RecurrentPPO in less than 1 percent | 17.4% and 0.6%, `results_depletion.tex` |
| 10 | When everybody's aggressive, we can't say for sure that RecurrentPPO is better than the stock rule | +0.41, 95% interval [−0.10, +0.77], `results_diffs.tex` |
| 10 | Three seeds beat the stock rule, and two came out just under it | 7.30, 7.23 and 6.81, then 6.40 and 6.32, against 6.41, `experiments/results/seed_means_h200.csv` |
| 10 | They're all about the same in the five other tests | The stock rule, RecurrentPPO and the informed reference are within 0.23 of each other in every test. RecurrentPPO leads the stock rule by +0.06, +0.05, +0.15 and +0.11, with intervals just above zero, and is 0.04 behind from a depleted start [−0.32, +0.06], `experiments/results/stats_h200.csv` |
| 11 | RecurrentPPO holds up only if we pick its best checkpoints | When everybody's aggressive, the last checkpoints deplete the stock in 54.2% of the episodes, against 0.6% for the best ones, `results_depletion.tex` |

*AI use: at Ahad's request, Claude Code (Opus 5.5) drafted this script on 2026-12-01 from the report's results, and built the slides on 2026-12-02. OpenAI Codex reviewed both that evening, and Claude Code corrected them where its review was right. On 2026-12-03, Claude Code rewrote both on Ahad's feedback, with the report's names on the slides and both benchmarks on every chart of our results. Ahad recorded Part 1 in their own words, and Claude Code matched the script and the slides to the recording. Claude Code also edited parts of the video: it transcribed the recordings on Ahad's computer to find the cuts, took out the mistakes and long pauses, removed the background noise with macOS's voice isolation, and laid the sound over the slides. Sean is responsible for the finished video. The voices are ours, and none of them is generated.*
