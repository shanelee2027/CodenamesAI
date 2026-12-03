# Model docs

One doc per model, named for the model — see `CLAUDE.md`'s naming rule
(descriptive names, not version numbers).

- [`learned_listener`](learned_listener.md): the incumbent.
- [`expected_words`](expected_words.md): the Gaussian baseline, and the
  incumbent's first stage.
- [`gaussian_win_value`](gaussian_win_value.md): the Gaussian model scored by
  the probability of winning, with V from policy iteration (thesis Section 4).
- [`gbt_win_value`](gbt_win_value.md): the GBT spymaster (`fresh_split_listener`)
  scored by the probability of winning, V by policy iteration in self-play
  against a simulated GBT guesser (thesis Section 5).
- [`gbt_reply_lookahead`](gbt_reply_lookahead.md): `gbt_win_value` with a
  one-move lookahead at the opponent's best reply on each after-board. Lost
  to `gbt_win_value` with gpt-oss (47.7%); not adopted.
- [`gbt_endgame_guess`](gbt_endgame_guess.md): `gbt_win_value` with an
  endgame convention (opponent at one word: clue fewer, guess one more at
  random). Chosen on 6% of endgame turns; 50.5%, not adopted.
- [`gbt_slip_recovery`](gbt_slip_recovery.md): `gbt_win_value` that plans for a
  guesser who slips (a careless click), realises which word was meant, and
  takes it with the +1. Tested with a slipping guesser wrapper.
- [`gbt_confident_plus_one`](gbt_confident_plus_one.md): `gbt_win_value` that
  plans for its guesser's +1 on the unfinished clue's next word, taken only
  when the guesser is sure of it (probability at least 0.5).
- [`gbt_blind_spot_plus_one`](gbt_blind_spot_plus_one.md): `gbt_confident_plus_one`
  that reads a surprising wrong pick as a sign the guesser does not see a
  word for that clue (a blind spot), and expects the +1 only on words it
  probably sees.
- [`gbt_blind_spot_early_plus_one`](gbt_blind_spot_early_plus_one.md):
  `gbt_blind_spot_plus_one` for a guesser that takes the +1 after the new
  clue's second pick, not at the end. A crude step toward comparing the +1
  word with the clue's next word.
- [`gbt_blind_spot_ordered_plus_one`](gbt_blind_spot_ordered_plus_one.md):
  the +1 before the new clue's first pick the guesser does not call clear;
  the spymaster's "clear" is a GBT-score cutoff fitted on gpt-oss's answers.
- [`gbt_blind_spot_ranked_plus_one`](gbt_blind_spot_ranked_plus_one.md):
  the +1 placed by the word's rank for its own clue, after the new picks
  that are right more often than a +1 of that rank.
- [`gbt_clear_spot_plus_one`](gbt_clear_spot_plus_one.md): the ranked
  placement, with the +1 predicted from gpt-oss's clear sets (no 0.5 gate).
- [`gbt_banked_plus_one`](gbt_banked_plus_one.md): the guesser banks every
  word it would go back for, one +1 a turn; W values the bank left after the
  turn with D(a, b, mo, mw), solved from a gpt-oss turn model.
- [`association_listener`](association_listener.md): the incumbent retrained
  with free-association counts, plus a pass priced on the absolute level they
  give.
- [`imitation_policy`](imitation_policy.md): a clue policy (one forward pass,
  no listener) imitating the incumbent; the control for the next one.
- [`gptoss_reward_policy`](gptoss_reward_policy.md): that policy fine-tuned by
  REINFORCE on gpt-oss's per-turn reward. Flat; stopped.
- [`win_actor_critic`](win_actor_critic.md): a clue policy trained by
  actor-critic on full games against the incumbent, with win/loss as the only
  reward.
- [`pick_temperature_listener`](pick_temperature_listener.md): the incumbent
  with per-pick listener temperatures in its reward.
- [`isa_listener`](isa_listener.md): the incumbent with a listener that has
  directional WordNet is-a features.
- [`conceptnet_listener`](conceptnet_listener.md): isa_listener plus ConceptNet
  relations and phrases.
- [`assoc_feature_listener`](assoc_feature_listener.md): conceptnet_listener
  plus gpt-oss's free associations as listener features.
- [`win_prob_listener`](win_prob_listener.md): the probability of winning as the
  objective, with any listener booster.
- [`within_turn_listener`](within_turn_listener.md): conceptnet_listener with
  later picks of a turn modelled separately in the reward.
- [`board_value_listener`](board_value_listener.md): win_prob_listener with a
  V that reads the board, fitted on simulated games.
- [`assoc_profile_listener`](assoc_profile_listener.md): assoc_feature_listener
  plus the clue's association profile and reverse associations as listener
  features.
- [`reply_lookahead_listener`](reply_lookahead_listener.md): win_prob_listener
  that works out the incumbent's reply on the board each clue leaves.
- [`pick_index_lookahead_listener`](pick_index_lookahead_listener.md):
  reply_lookahead_listener with the assoc booster and a pick-index model of
  our turn.
- [`stop_listener`](stop_listener.md): win_prob_listener with a listener
  that can end its turn, trained on which words gpt-oss says a clue points at.
- [`stop_net_words_listener`](stop_net_words_listener.md): stop_listener
  valued in expected net words (+1, -0.2, -1, -10) instead of P(win).
- [`overpromise_listener`](overpromise_listener.md): stop_net_words_listener
  with a cost per promised word the guesser stops short of; the number is
  chosen by the objective again.
- [`win_prob_overpromise_listener`](win_prob_overpromise_listener.md):
  stop_listener's P(win) objective (strict STOP listener) with
  overpromise_listener's cost per promised word not attempted, converted to
  win probability at the current score; the number is the objective's.
- [`profile_temperature_listener`](profile_temperature_listener.md):
  assoc_profile_listener with per-pick temperatures fitted for its booster.

The incumbent has been evaluated on the frozen suite once, against a Sonnet
spymaster (docs/log.md): 58% of games, sign p = 0.017.
